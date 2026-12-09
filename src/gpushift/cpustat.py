"""CPU, memory and storage readings for the dashboard: load per core, CPU
temperature (see CpuTemp), RAM,
the programs using the most CPU and the most RAM, and each drive's space and
disk traffic. The daemon samples every few seconds; a sample covers the time
since the previous one.

Per-program load and memory come from the "Process" performance counters on
Windows (one cheap query for all processes; psutil would open every process,
which takes over a second on a busy machine) and from psutil elsewhere.

A program's memory is its private RAM: what it holds that the OS can't drop
and reread (the same measure the scheduler books jobs by, see
_proc.tree_memory). The programs don't add up to the machine's used RAM: the
kernel, the file cache and shared pages belong to no program."""

from __future__ import annotations

import os
import time

import psutil

TOP = 5
MAX_DISKS = 8
SKIP_FS = {"", "squashfs", "tmpfs", "devtmpfs", "overlay", "proc", "sysfs", "autofs"}


class Sampler:
    def __init__(self):
        self.procs: dict[int, psutil.Process] = {}
        self.pdh = _Pdh() if os.name == "nt" else None
        psutil.cpu_percent(percpu=True)  # start the first interval
        self._per_process()
        self.io_last = self._io()
        self.temp = CpuTemp()

    def sample(self, job_of: dict[int, int] | None = None) -> dict:
        """job_of: pid -> gpushift job id, to label job processes."""
        job_of = job_of or {}
        cores = psutil.cpu_percent(percpu=True)
        n = len(cores) or 1
        vm = psutil.virtual_memory()
        load: dict[str, float] = {}
        mem: dict[str, float] = {}
        for pid, name, pct, private in self._per_process():
            if pid in job_of:
                name = f"job {job_of[pid]}"
            if private > 0:
                mem[name] = mem.get(name, 0.0) + private
            pct /= n  # share of the whole machine
            if pct > 0:
                load[name] = load.get(name, 0.0) + pct
        top = sorted(((k, v) for k, v in load.items() if v >= 0.05), key=lambda kv: -kv[1])[:TOP]
        top_mem = sorted(((k, int(v) // 2**20) for k, v in mem.items() if v >= 2**20), key=lambda kv: -kv[1])[:TOP]
        return {
            "at": time.time(),
            "load_pct": round(sum(cores) / n, 1),
            "temp_c": self.temp.read(),
            "cores_pct": cores,
            "mem_used_mb": (vm.total - vm.available) // 2**20,
            "mem_total_mb": vm.total // 2**20,
            "top": [{"name": k, "pct": round(v, 1)} for k, v in top],
            "top_mem": [{"name": k, "mb": v} for k, v in top_mem],
            "disks": disks(),
            "io": self._io_rate(),
        }

    def _io(self) -> tuple[float, int, int] | None:
        try:
            c = psutil.disk_io_counters()
        except (OSError, RuntimeError):
            return None
        return None if c is None else (time.time(), c.read_bytes, c.write_bytes)

    def _io_rate(self) -> dict | None:
        """MB/s read and written across all disks since the last sample."""
        now, last = self._io(), self.io_last
        self.io_last = now
        if not now or not last or now[0] <= last[0]:
            return None
        dt = now[0] - last[0]
        return {
            "read_mb_s": round(max(0, now[1] - last[1]) / dt / 2**20, 1),
            "write_mb_s": round(max(0, now[2] - last[2]) / dt / 2**20, 1),
        }

    def _per_process(self) -> list[tuple[int, str, float, float]]:
        """(pid, name, % of one core since the last call, bytes of private RAM)."""
        if self.pdh is not None:
            rows = self.pdh.read()
            if rows is not None:
                return rows
            self.pdh = None  # counters unavailable: fall back to psutil
        out, seen = [], {}
        for p in psutil.process_iter(["name", "memory_info"]):
            q = self.procs.get(p.pid, p)
            seen[p.pid] = q
            try:
                pct = q.cpu_percent(None)
            except psutil.Error:
                continue
            if p.pid:  # pid 0 is the idle process
                out.append((p.pid, (p.info["name"] or "?").removesuffix(".exe"), pct, _private(p.info["memory_info"])))
        self.procs = seen
        return out


CPU_TEMP_NAMES = ("CPU Package", "Core (Tctl/Tdie)", "Core (Tdie)", "Core (Tctl)", "Tctl", "Tdie", "Package id 0")
TEMP_EVERY = 10.0  # seconds between Windows readings (each starts a PowerShell)
TEMP_RETRY = 60.0  # ... and while no monitor answers

_PS_TEMP = (
    "foreach ($ns in 'root/LibreHardwareMonitor','root/OpenHardwareMonitor') { try { "
    "Get-CimInstance -Namespace $ns -ClassName Sensor -Filter \"SensorType='Temperature'\" -ErrorAction Stop "
    "| ForEach-Object { '{0}|{1}|{2}' -f $_.Identifier, $_.Name, $_.Value }; break } catch {} }"
)


def pick_cpu_temp(sensors: list[tuple[str, str, float]]) -> float | None:
    """The CPU temperature from (source, name, °C) readings: the package (Intel)
    or Tctl/Tdie (AMD) sensor, else the hottest CPU sensor. Sources are hardware
    monitor identifiers such as /amdcpu/0/temperature/2, or Linux hwmon chips
    such as k10temp."""
    cpu = [
        (name, t)
        for src, name, t in sensors
        if t is not None
        and 0 < t < 150
        and ("cpu/" in src.lower() or src in ("k10temp", "coretemp", "zenpower", "cpu_thermal"))
    ]
    for want in CPU_TEMP_NAMES:
        for name, t in cpu:
            if name == want:
                return round(t, 1)
    return round(max(t for _, t in cpu), 1) if cpu else None


class CpuTemp:
    """CPU temperature in °C, or None when the machine doesn't report one.

    Linux and others: psutil's hwmon sensors. Windows has no sensor API without
    a kernel driver; LibreHardwareMonitor (or OpenHardwareMonitor) has one and,
    while it runs, publishes its sensors over WMI. Querying WMI takes a
    PowerShell, so a background thread reads it now and then."""

    def __init__(self):
        self.value: float | None = None
        self._next = 0.0
        self._busy = False

    def read(self) -> float | None:
        if os.name != "nt":
            try:
                found = psutil.sensors_temperatures()
            except (AttributeError, OSError):
                return None
            return pick_cpu_temp([(chip, s.label, s.current) for chip, rows in found.items() for s in rows])
        now = time.monotonic()
        if not self._busy and now >= self._next:
            import threading

            self._busy = True
            threading.Thread(target=self._read_windows, daemon=True).start()
        return self.value

    def _read_windows(self) -> None:
        import subprocess

        from ._proc import NO_WINDOW

        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", _PS_TEMP],
                capture_output=True,
                text=True,
                timeout=20,
                creationflags=NO_WINDOW,
            ).stdout
            rows = []
            for line in out.splitlines():
                src, _, rest = line.partition("|")
                name, _, val = rest.rpartition("|")
                try:
                    rows.append((src, name, float(val.replace(",", "."))))
                except ValueError:
                    pass
            self.value = pick_cpu_temp(rows)
        except (OSError, subprocess.SubprocessError):
            self.value = None
        finally:
            self._next = time.monotonic() + (TEMP_EVERY if self.value is not None else TEMP_RETRY)
            self._busy = False


def _private(mi) -> float:
    """Bytes of private RAM from a psutil memory_info (None: not readable)."""
    if mi is None:
        return 0
    if os.name == "nt":
        return min(mi.private, mi.rss)
    return max(0, mi.rss - getattr(mi, "shared", 0))


def disks() -> list[dict]:
    """Space on each local drive (not CD drives, network shares or system mounts)."""
    out, seen = [], set()
    for p in psutil.disk_partitions(all=False):
        if p.fstype.lower() in SKIP_FS or "cdrom" in p.opts or p.device in seen:
            continue
        if p.mountpoint.startswith(("/snap", "/boot", "/var/lib/docker")):
            continue
        try:
            u = psutil.disk_usage(p.mountpoint)
        except OSError:  # card reader without a card, drive went away, ...
            continue
        seen.add(p.device)
        out.append(
            {
                "mount": p.mountpoint,
                "total_mb": u.total // 2**20,
                "used_mb": u.used // 2**20,
                "free_mb": u.free // 2**20,
            }
        )
    return out[:MAX_DISKS]


class _Pdh:
    r"""\Process(*)\% Processor Time and \Process(*)\Working Set - Private,
    paired with \Process(*)\ID Process by position: the counters of one query
    list the processes in the same order. (Not by instance name: every chrome
    process is listed as plain "chrome".)"""

    def __init__(self):
        import ctypes
        from ctypes import wintypes

        self.ct, self.wt = ctypes, wintypes
        self.lib = ctypes.WinDLL("pdh")
        self.q, self.cpu, self.pid = wintypes.HANDLE(), wintypes.HANDLE(), wintypes.HANDLE()
        self.mem = wintypes.HANDLE()
        self.ok = (
            self.lib.PdhOpenQueryW(None, None, ctypes.byref(self.q)) == 0
            and self.lib.PdhAddEnglishCounterW(self.q, r"\Process(*)\% Processor Time", None, ctypes.byref(self.cpu))
            == 0
            and self.lib.PdhAddEnglishCounterW(self.q, r"\Process(*)\ID Process", None, ctypes.byref(self.pid)) == 0
        )
        # Memory is an extra: without it the CPU readings still work.
        self.mem_ok = self.ok and (
            self.lib.PdhAddEnglishCounterW(self.q, r"\Process(*)\Working Set - Private", None, ctypes.byref(self.mem))
            == 0
        )
        if self.ok:
            self.lib.PdhCollectQueryData(self.q)

    def _values(self, counter) -> list[tuple[str, float]] | None:
        """(instance name, value) per process, in the order Windows lists them."""
        ct, wt = self.ct, self.wt

        class Fmt(ct.Structure):
            _fields_ = (("status", wt.DWORD), ("value", ct.c_double))

        class Item(ct.Structure):
            _fields_ = (("name", wt.LPWSTR), ("fmt", Fmt))

        fmt = 0x200 | 0x8000  # PDH_FMT_DOUBLE | PDH_FMT_NOCAP100 (a process can use several cores)
        size, count = wt.DWORD(0), wt.DWORD(0)
        self.lib.PdhGetFormattedCounterArrayW(counter, fmt, ct.byref(size), ct.byref(count), None)
        if not size.value:
            return []
        buf = (ct.c_byte * size.value)()
        if self.lib.PdhGetFormattedCounterArrayW(counter, fmt, ct.byref(size), ct.byref(count), buf) != 0:
            return None
        items = ct.cast(buf, ct.POINTER(Item))
        return [(items[i].name, items[i].fmt.value) for i in range(count.value)]

    def read(self) -> list[tuple[int, str, float, float]] | None:
        if not self.ok or self.lib.PdhCollectQueryData(self.q) != 0:
            return None
        cpu, pids = self._values(self.cpu), self._values(self.pid)
        if cpu is None or pids is None or not _same_processes(cpu, pids):
            return None
        mem = self._values(self.mem) if self.mem_ok else None
        if mem is None or not _same_processes(cpu, mem):
            mem = [("", 0.0)] * len(cpu)
        out = []
        for (inst, pct), (_, pid), (_, private) in zip(cpu, pids, mem, strict=True):
            if int(pid) == 0:  # _Total, Idle
                continue
            out.append((int(pid), inst.split("#")[0], pct, private))
        return out


def _same_processes(a: list, b: list) -> bool:
    return len(a) == len(b) and all(x[0] == y[0] for x, y in zip(a, b, strict=True))
