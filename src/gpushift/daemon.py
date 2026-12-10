"""The scheduler daemon: ``gpushift daemon``.

Every second: heartbeat, recover lost runners, enforce eviction timeouts,
and (in normal mode) start whatever the scheduler says may start. One daemon
per user, guaranteed by an OS file lock."""

from __future__ import annotations

import logging
import logging.handlers
import os
import shutil
import sys
import time
from pathlib import Path

from . import _proc, config, control, cpustat, db, gpus, nodes, notify, outside, paths, scheduler

log = logging.getLogger("gpushift.daemon")


TICK = float(os.environ.get("GPUSHIFT_TICK", "1.0"))
GPU_POLL = float(os.environ.get("GPUSHIFT_GPU_POLL", "5.0"))
# A queued job is reported once RAM has kept it from starting for this many seconds.
RAM_WAIT_NOTIFY = float(os.environ.get("GPUSHIFT_RAM_WAIT", "600"))
RAM_LOW_POLLS = 2  # readings in a row that must show RAM running out before a job is stopped


# ---------------------------------------------------------------- locking


class Lock:
    """Non-blocking exclusive lock on a file, released when the process dies."""

    def __init__(self, path: Path):
        self.path = path
        self.fh = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+")  # noqa: SIM115 - held open for the lifetime of the lock
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        self.fh = fh
        return True

    def release(self) -> None:
        if self.fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        self.fh.close()
        self.fh = None


def is_running() -> bool:
    lk = Lock(paths.daemon_lock())
    if lk.acquire():
        lk.release()
        return False
    return True


def start_background(wait: float = 30.0) -> bool:
    """Start the daemon detached (if not running). Returns True once it is up,
    False if it exits first or is not up within ``wait`` seconds. Starting can
    take many seconds on a busy machine (imports, antivirus scans)."""
    if is_running():
        return True
    p = _proc.spawn_detached([_proc.windowless_python(), "-m", "gpushift", "daemon"])
    deadline = time.time() + wait
    while time.time() < deadline:
        if is_running():
            return True
        if p.poll() is not None:
            # It exited: crashed, or lost the race to another daemon that is up now.
            return is_running()
        time.sleep(0.1)
    return is_running()


def stop() -> bool:
    con = db.connect()
    pid = db.get_kv(con, "daemon_pid")
    ctime = db.get_kv(con, "daemon_ctime")
    if not is_running():
        return False
    # Only the daemon: runners are its children, and running jobs must survive
    # a stop. The next daemon adopts them.
    ok = _proc.kill(pid, ctime) if pid else False
    for _ in range(50):
        if not is_running():
            return True
        time.sleep(0.1)
    return ok


# ---------------------------------------------------------------- helpers


def install_pylib() -> None:
    """Expose gpushift.checkpoint to job processes in any Python environment."""
    d = paths.pylib_dir() / "gpushift"
    d.mkdir(parents=True, exist_ok=True)
    (d / "__init__.py").write_text('"""gpushift job-side helpers (checkpoint only)."""\n')
    shutil.copyfile(Path(__file__).with_name("checkpoint.py"), d / "checkpoint.py")


def _setup_logging() -> None:
    paths.state_dir().mkdir(parents=True, exist_ok=True)
    h = logging.handlers.RotatingFileHandler(paths.daemon_log(), maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h)
    log.setLevel(logging.INFO)
    if sys.stderr is not None and sys.stderr.isatty():
        log.addHandler(logging.StreamHandler())


class Daemon:
    def __init__(self):
        self.con = db.connect()
        # mtime before load: an edit in between is then picked up by the next reload.
        self.cfg_mtime = self._cfg_mtime()
        self.cfg = config.load()
        self.gpu_state: list[gpus.GPU] = list(self.cfg.detected)
        self.last_gpu_poll = 0.0
        self.procs: dict[int, int] | None = None  # pid -> GPU MiB, from the last poll
        self.capacity: dict[int, int] | None = None  # MiB per GPU packed jobs may book
        self.ram: int | None = None  # MiB of RAM jobs may book in total
        self.ram_max: int | None = None  # ... if no other program used any (RAM minus the reserve)
        self.ram_left: tuple[int, int] | None = None  # (MiB of RAM not in use, MiB of RAM), last reading
        self.ram_low_polls = 0  # readings in a row with less than ram_low_perc of RAM left
        self.ram_wait: dict[int, float] = {}  # queued job id -> since when RAM keeps it from starting
        self.ram_told: set[tuple] = set()  # RAM warnings given: (job id, "wait") or (job id, attempt, "over"/"stop")
        self.cpu: cpustat.Sampler | None = None  # made when a dashboard first asks (slow to set up on Windows)
        self.snap: _proc.Snapshot | None = None  # process tree, taken once per poll
        self.job_pids: dict[int, set[int]] = {}  # job id -> its processes (runner and job), per poll
        self.cpu_seen: dict[int, tuple[float, float]] = {}  # job id -> (when, CPU seconds its processes had used)
        self.cpu_limited: dict[int, tuple] = {}  # job id -> the (priority, reserve) limits its processes got
        self.outside = outside.Scanner()  # heavy work agents run without the queue
        self.last_outside = 0.0
        self.listener = nodes.Listener()  # for machines that joined this one (`gpushift serve`)

    def _cfg_mtime(self) -> float:
        try:
            return paths.config_file().stat().st_mtime
        except FileNotFoundError:
            return 0.0

    def maybe_reload_config(self) -> None:
        m = self._cfg_mtime()
        if m == self.cfg_mtime:
            return
        self.cfg_mtime = m
        try:
            self.cfg = config.load()
            self.last_gpu_poll = 0.0  # the GPUs and the RAM for jobs follow the config: read them again now
            log.info("config reloaded: %s", self.cfg.to_dict())
        except config.ConfigError as e:
            log.error("config invalid, keeping previous: %s", e)

    def poll_gpus(self) -> None:
        now = time.time()
        if now - self.last_gpu_poll < GPU_POLL:
            return
        self.last_gpu_poll = now
        try:
            every = gpus.query()
            self.gpu_state = [g for g in every if g.index in self.cfg.gpus]
            # All GPUs, not just the usable ones: config.load() detects from this.
            db.set_kv(self.con, "gpu_state", [g.to_dict() for g in every])
            db.set_kv(self.con, "gpu_state_at", now)
        except gpus.GPUQueryError as e:
            log.warning("%s", e)
        self.read_job_processes()
        self.limit_cpu()
        self.measure_ram()
        self.check_ram()
        self.procs = gpus.per_process(set().union(*self.job_pids.values()))
        self.measure_jobs()
        self.measure_cpu_use()
        self.check_stalls()
        self.check_outside()
        self.poll_cpu()

    def read_job_processes(self) -> None:
        """One process snapshot per poll, and the processes of each active job
        (its runner and everything under it)."""
        try:
            self.snap = _proc.Snapshot()
        except Exception:  # never let a reading stop the scheduler
            log.exception("process snapshot failed")
            self.snap, self.job_pids = None, {}
            return
        self.job_pids = {}
        for j in db.active(self.con):
            pids: set[int] = set()
            for pid, ctime in ((j["runner_pid"], j["runner_ctime"]), (j["pid"], j["pid_ctime"])):
                if _proc.get_proc(pid, ctime) is not None:
                    pids.update(self.snap.tree(pid))
            self.job_pids[j["id"]] = pids

    def limit_cpu(self) -> None:
        """Runners limit their own job's CPU use; this covers jobs that started
        before an update or a config change."""
        limits = (self.cfg.cpu_low_priority, self.cfg.cpu_reserve)
        for jid, pids in self.job_pids.items():
            if pids and self.cpu_limited.get(jid) != limits:
                _proc.limit_cpu(pids, *limits)
                self.cpu_limited[jid] = limits
        self.cpu_limited = {k: v for k, v in self.cpu_limited.items() if k in self.job_pids}

    def poll_cpu(self) -> None:
        """CPU, memory and disk readings. Only the dashboard shows them, so they
        are only taken while one is open."""
        from . import ui

        if not ui.being_viewed():
            return
        job_of = {}
        for jid, pids in self.job_pids.items():
            job_of.update(dict.fromkeys(pids, jid))
        try:
            if self.cpu is None:
                self.cpu = cpustat.Sampler()
            db.set_kv(self.con, "cpu_state", self.cpu.sample(job_of))
        except Exception:  # a dashboard reading must never stop the scheduler
            log.exception("cpu reading failed")

    def measure_jobs(self) -> None:
        """Record how much GPU memory each running job uses (and its peak),
        and how much is left for packed jobs."""
        if self.procs is None:
            self.capacity = None
            db.set_kv(self.con, "pack_capacity", None)
            return
        active = db.active(self.con)
        job_vram = {}
        for j in active:
            pids = self.job_pids.get(j["id"])
            if not pids:
                continue
            mib = sum(self.procs.get(pid, 0) for pid in pids)
            job_vram[j["id"]] = mib
            if mib > (j["peak_vram_mb"] or 0) and j["state"] == "running":
                with db.tx(self.con):
                    db.update(self.con, j["id"], peak_vram_mb=mib)
        db.set_kv(self.con, "job_vram", job_vram)
        self.capacity = control.pack_capacity(self.gpu_state, job_vram, active)
        db.set_kv(self.con, "pack_capacity", self.capacity)

    def measure_cpu_use(self) -> None:
        """CPU cores each running job keeps busy, between the last two polls
        (tells a job that is hung from one that is slow)."""
        cores: dict[int, float] = {}
        now = time.time()
        try:
            for jid, pids in self.job_pids.items():
                used = _proc.tree_cpu_seconds(pids)
                prev = self.cpu_seen.get(jid)
                self.cpu_seen[jid] = (now, used)
                if prev and now > prev[0]:
                    cores[jid] = round(max(0.0, used - prev[1]) / (now - prev[0]), 2)
            self.cpu_seen = {k: v for k, v in self.cpu_seen.items() if k in self.job_pids}
        except Exception:  # never let a reading stop the scheduler
            log.exception("CPU use reading failed")
        db.set_kv(self.con, "job_cpu", cores)

    def check_stalls(self) -> None:
        """Note, once per job, when a running job looks stuck: its session hears
        about it (hook, gpushift wait) and the desktop shows it. Nothing is cancelled."""
        try:
            cores = db.get_kv(self.con, "job_cpu", {}) or {}
            speeds = control.gpu_speeds(self.con)
            now = time.time()
            for j in db.active(self.con):
                if j.get("stall_note"):
                    continue
                info = control.stall(self.con, j, now, speeds)
                c = cores.get(str(j["id"]), cores.get(j["id"]))
                if info is None or c is None:
                    continue
                note = notify.stall_text(info, c)
                with db.tx(self.con):
                    db.update(self.con, j["id"], where_state="running", stall_note=note)
                log.warning("job %s looks stuck: %s", j["id"], note)
                if self.cfg.notify_desktop != "off":
                    what = f"job {j['id']} ({j['tag']})" if j.get("tag") else f"job {j['id']}"
                    notify.desktop(f"gpushift: {what} looks stuck", note[:200])
        except Exception:  # never let a check stop the scheduler
            log.exception("stall check failed")

    def check_outside(self) -> None:
        """Note long or RAM-hungry work that Claude sessions run without the
        queue: the session hears about it once (hook) and the desktop shows it."""
        now = time.time()
        if self.snap is None or now - self.last_outside < outside.EVERY:
            return
        try:
            skip = {os.getpid()}.union(*self.job_pids.values())
            heavy = self.outside.scan(self.snap, skip, now)
            if heavy is None:  # more processes to look at: go on at the next poll
                return
            self.last_outside = now
            with db.tx(self.con):
                before = {(r["pid"], r["ctime"]): r for r in db.get_kv(self.con, "outside", [])}
                for r in heavy:
                    r["told"] = before.get((r["pid"], r["ctime"]), {}).get("told", False)
                if heavy or before:
                    db.set_kv(self.con, "outside", heavy)
            for r in heavy:
                if (r["pid"], r["ctime"]) in before:
                    continue
                log.warning("outside the queue: %s", notify.outside_text(r))
                if self.cfg.notify_desktop != "off":
                    notify.desktop("gpushift: heavy work outside the queue", notify.outside_text(r)[:200])
        except Exception:  # never let a check stop the scheduler
            log.exception("check for work outside the queue failed")
            self.last_outside = now

    def measure_ram(self) -> None:
        """Record how much RAM each active job uses (and its peak while running),
        and how much RAM is left for jobs to book."""
        try:
            total, used = _proc.system_memory()
            # job_ram (private) is what jobs need; resident also covers their
            # mapped files, which count neither as booked nor as other programs' use.
            resident, job_ram, peaks = {}, {}, {}
            for jid, pids in self.job_pids.items():
                if pids:
                    resident[jid], job_ram[jid], peaks[jid] = _proc.tree_memory(pids)
            for j in db.active(self.con):
                peak = peaks.get(j["id"], 0)
                if j["state"] == "running" and peak > (j["peak_ram_mb"] or 0):
                    with db.tx(self.con):
                        db.update(self.con, j["id"], peak_ram_mb=peak)
            self.ram = control.ram_capacity(total, used, resident, self.cfg.ram_reserve_perc)
            self.ram_max = int(total * (100 - self.cfg.ram_reserve_perc) / 100)
            self.ram_left = (max(0, total - used), total)
        except Exception:  # never let a reading stop the scheduler
            log.exception("RAM reading failed")
            self.ram, self.ram_max, self.ram_left, job_ram = None, None, None, {}
        db.set_kv(self.con, "job_ram", job_ram)
        db.set_kv(self.con, "ram_capacity", self.ram)
        db.set_kv(self.con, "ram_max", self.ram_max)
        db.set_kv(self.con, "ram_capacity_at", time.time())

    def ram_warn(self, j: dict, key: tuple, note: str, title: str) -> None:
        """Record a RAM warning for a job (its session hears it from the hook
        or `gpushift wait`) and show it on the desktop. Once per ``key``."""
        self.ram_told.add(key)
        with db.tx(self.con):
            db.update(self.con, j["id"], where_state=("queued", *db.ACTIVE), ram_note=note, ram_told=0)
        log.warning("job %s: %s", j["id"], note)
        if self.cfg.notify_desktop != "off":
            what = f"job {j['id']} ({j['tag']})" if j.get("tag") else f"job {j['id']}"
            notify.desktop(f"gpushift: {what} {title}", note[:200])

    def check_ram(self) -> None:
        """Say so when RAM keeps a queued job from starting or a running job
        uses more than it was booked for, and make room when RAM runs out."""
        try:
            machine = control.machine_from_config(self.cfg, None, None, self.ram, self.ram_max)
            if machine.ram is None or self.ram_left is None or db.get_mode(self.con) != "normal":
                self.ram_wait, self.ram_low_polls = {}, 0
                return
            self.check_ram_waits(machine)
            self.check_ram_use(machine)
        except Exception:  # never let a check stop the scheduler
            log.exception("RAM check failed")

    def check_ram_waits(self, machine: scheduler.Machine) -> None:
        """Queued jobs that RAM alone keeps from starting, whatever the other jobs do."""
        now = time.time()
        waits: dict[int, float] = {}
        for j in db.queued(self.con):
            j["ram_need"] = control.ram_need(self.con, j, machine.ram_max)
            req = control.req_of(j)
            why = scheduler.ram_never(req, machine)
            if why is None:
                continue
            since = waits[j["id"]] = self.ram_wait.get(j["id"], now)
            big = scheduler.too_big(req, machine)
            if (j["id"], "wait") in self.ram_told or (not big and now - since < RAM_WAIT_NOTIFY):
                continue
            self.ram_warn(j, (j["id"], "wait"), notify.ram_wait_text(why, big, now - since), "can't start")
        for jid in self.ram_wait.keys() - waits.keys():
            if (jid, "wait") in self.ram_told:  # RAM no longer keeps it waiting: the warning is over
                self.ram_told.discard((jid, "wait"))
                with db.tx(self.con):
                    db.update(self.con, jid, where_state="queued", ram_note=None)
        self.ram_wait = waits

    def check_ram_use(self, machine: scheduler.Machine) -> None:
        """Running jobs that use more RAM than they were booked for: a warning
        when the jobs together are over what they may book, and, when the
        machine is about to run out of RAM, the newest of them that can safely
        be stopped goes back to the queue."""
        left, total = self.ram_left
        perc = self.cfg.ram_low_perc
        low = perc > 0 and left < total * perc / 100
        self.ram_low_polls = self.ram_low_polls + 1 if low else 0
        active = db.active(self.con)
        over = control.ram_over(self.con, active, machine.ram_max)
        if not over:
            return
        if low or control.ram_booked_total(self.con, active, machine.ram_max) > machine.ram:
            for j, used, booked in over:
                key = (j["id"], j["attempts"], "over")
                if key not in self.ram_told:
                    text = notify.ram_over_text(used, booked, left if low else None)
                    self.ram_warn(j, key, text, "uses more RAM than booked")
        if self.ram_low_polls < RAM_LOW_POLLS or any(j["state"] == "evicting" for j in active):
            return  # not sure yet, or a job is already on its way out
        safe = [
            (j, used, booked)
            for j, used, booked in over
            if j["pid"]
            and (j["id"], j["attempts"], "stop") not in self.ram_told  # one try per run
            and (control.is_resumable(j) or j["restartable"])
        ]
        if not safe:
            return
        j, used, booked = max(safe, key=lambda s: s[0]["started_at"] or 0.0)
        key = (j["id"], j["attempts"], "stop")
        if control.evict_for_ram(self.con, j):
            self.ram_low_polls = 0
            text = notify.ram_stopped_text(used, booked, left, control.is_resumable(j))
            self.ram_warn(j, key, text, "was stopped: RAM ran low")
        else:
            self.ram_told.add(key)

    def mem_ok(self) -> set[int] | None:
        return control.mem_ok(self.cfg, self.gpu_state)

    def schedule(self) -> None:
        machine = control.machine_from_config(self.cfg, self.mem_ok(), self.capacity, self.ram, self.ram_max)
        now = time.time()
        with db.tx(self.con):
            if db.get_mode(self.con) != "normal":
                return
            guard, fair = self.cfg.starvation_guard, self.cfg.fair_share
            running, queued, remaining, durations, res, waiting, per_gpu = control.decide(
                self.con, machine, guard, fair, self.cfg.reorder_slack, now
            )
            starts = scheduler.plan(
                [control.req_of(j) for j in queued if j["id"] not in waiting],
                running,
                machine,
                guard,
                durations=durations,
                remaining=remaining,
                per_gpu=per_gpu,
            )
            jumped = [jid for jid, _ in starts if jid in res.moved]
            if jumped:
                log.info(
                    "job %s runs ahead of job %s: saves %.0f min of waiting in total",
                    ", ".join(map(str, jumped)),
                    ", ".join(map(str, res.passed)),
                    res.gain / 60,
                )
            control.promise(self.con, res if jumped else scheduler.Reorder(res.order, res.est), now)
            for jid, g in starts:
                db.update(
                    self.con,
                    jid,
                    where_state="queued",
                    state="running",
                    gpus=g,
                    started_at=now,
                    runner_pid=None,
                    runner_ctime=None,
                    pid=None,
                    pid_ctime=None,
                    exit_code=None,
                    frozen_at=None,
                    paused_s=0.0,
                    evict_requested_at=None,
                    ram_note=None,  # what RAM kept it waiting for is over
                )
                self.ram_told.discard((jid, "wait"))
        for jid, g in starts:
            try:
                p = _proc.spawn_detached([_proc.console_python(), "-m", "gpushift.runner", str(jid)])
                log.info("started job %s on gpus %s (runner pid %s)", jid, g, p.pid)
            except OSError as e:
                log.error("could not start runner for job %s: %s", jid, e)
                with db.tx(self.con):
                    db.update(self.con, jid, state="failed", ended_at=time.time(), note=f"could not start runner: {e}")

    def tick(self) -> None:
        db.set_kv(self.con, "daemon_heartbeat", time.time())
        self.maybe_reload_config()
        for jid in control.reconcile(self.con):
            log.warning("job %s: runner lost", jid)
        for jid in control.enforce_evict_timeout(self.con, self.cfg.evict_timeout):
            log.warning("job %s did not checkpoint in time; frozen", jid)
        for jid, dep, state in control.cancel_orphans(self.con):
            log.info("job %s cancelled: job %s, which it waited for, %s", jid, dep, state)
        self.poll_gpus()
        self.listener.check(self.con)
        self.schedule()
        self.notify_ended()

    def notify_ended(self) -> None:
        """Desktop notification for jobs that ended since the last tick."""
        until = db.get_kv(self.con, "desktop_notified_until")
        if until is None:  # first run: don't announce old history
            db.set_kv(self.con, "desktop_notified_until", time.time())
            return
        rows = self.con.execute(
            "SELECT * FROM jobs WHERE state IN ('done','failed','cancelled') AND ended_at > ? ORDER BY ended_at",
            (until,),
        ).fetchall()
        if not rows:
            return
        for j in map(db.decode, rows):
            if self.cfg.notify_desktop == "all" or (self.cfg.notify_desktop == "failures" and j["state"] == "failed"):
                notify.desktop(*notify.job_ended(j))
        db.set_kv(self.con, "desktop_notified_until", rows[-1]["ended_at"])

    def run(self) -> None:
        log.info("gpushift daemon started (pid %s) gpus=%s slots=%s", os.getpid(), self.cfg.gpus, self.cfg.slots)
        if self.cfg.ui_port:
            from . import ui

            ui.serve(self.cfg.ui_port)
        nodes.start_worker()  # reports to the machine this one joined, if any (`gpushift join`)
        while True:
            try:
                self.tick()
            except Exception:  # keep the queue alive no matter what
                log.exception("tick failed")
            time.sleep(TICK)


def main() -> int:
    lock = Lock(paths.daemon_lock())
    # Retry briefly: `is_running()` probes take the lock for a moment.
    for _ in range(20):
        if lock.acquire():
            break
        time.sleep(0.1)
    else:
        print("gpushift daemon is already running", file=sys.stderr)
        return 1
    _setup_logging()
    install_pylib()
    con = db.connect()
    db.set_kv(con, "daemon_pid", os.getpid())
    db.set_kv(con, "daemon_ctime", _proc.create_time(os.getpid()))
    db.set_kv(con, "daemon_started", time.time())
    try:
        Daemon().run()
    except KeyboardInterrupt:
        pass
    finally:
        lock.release()
    return 0
