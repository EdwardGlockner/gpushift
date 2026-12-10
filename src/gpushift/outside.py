"""Heavy work that Claude sessions run without the queue.

The hook can't tell from a command how long it will run or how much RAM it
will take, so the daemon looks at what is running: every process an agent
starts inherits CLAUDE_CODE_SESSION_ID, also when it was detached from its
shell. A run that keeps the CPU busy for long, or holds a lot of RAM, is
reported to its session and to the user. Nothing is stopped."""

from __future__ import annotations

import os
import time

import psutil

from . import _proc

EVERY = float(os.environ.get("GPUSHIFT_OUTSIDE_EVERY", "60"))  # seconds between scans
LONG_S = float(os.environ.get("GPUSHIFT_OUTSIDE_LONG", "900"))  # a run this long is heavy ...
BIG_MB = 4096  # ... or one that holds this much RAM
BIG_S = 180.0  # ... for this long
CORES = 0.5  # and only if it keeps this many cores busy on average (a server that waits for requests doesn't)
LOOK_S = 0.05  # seconds per call spent on processes not seen before (the scheduler waits meanwhile)
SESSION = "CLAUDE_CODE_SESSION_ID"


class Scanner:
    def __init__(self):
        self.known: dict[int, tuple[str, float] | None] = {}  # pid -> (session, start time); None: not an agent's
        self.cpu: dict[int, float] = {}  # pid -> CPU seconds at the last scan
        self.used: dict[tuple[int, float], float] = {}  # run -> CPU seconds so far, ended processes included

    def _look(self, pid: int) -> tuple[str, float] | None:
        try:
            p = psutil.Process(pid)
            env = p.environ()
            session = env.get(SESSION)
            if not session or "GPUSHIFT_JOB_ID" in env:  # a job went through the queue, whichever one
                return None
            return session, p.create_time()
        except (psutil.Error, OSError):  # another user's or a system process
            return None

    def scan(self, snap: _proc.Snapshot, skip: set[int], now: float) -> list[dict] | None:
        """The heavy runs, as {pid, ctime, session, command, ran_s, cores, ram_mb}.
        skip: gpushift's own processes and its jobs'. A run is a process an
        agent started and everything under it. None: there are processes left
        to look at, so call again soon."""
        self.known = {pid: v for pid, v in self.known.items() if pid in snap.parent}
        start = time.perf_counter()
        for n, pid in enumerate([p for p in snap.parent if p not in self.known]):
            if n >= 5 and time.perf_counter() - start > LOOK_S:
                return None
            self.known[pid] = self._look(pid)
        ours = {pid: v for pid, v in self.known.items() if v and pid not in skip}
        runs: dict[int, list[int]] = {}
        for pid, (session, _) in ours.items():
            root = pid
            for up in snap.ancestors(pid):
                if up not in ours or ours[up][0] != session:
                    break
                root = up
            runs.setdefault(root, []).append(pid)
        cpu, used, heavy = {}, {}, []
        for root, pids in runs.items():
            session, ctime = ours[root]
            seen = (root, ctime) in self.used
            total = self.used.get((root, ctime), 0.0)
            for pid in pids:
                cpu[pid] = _proc.tree_cpu_seconds([pid])
                total += max(0.0, cpu[pid] - (self.cpu.get(pid, 0.0) if seen else 0.0))
            used[root, ctime] = total
            ran = now - ctime
            if ran < min(LONG_S, BIG_S) or total < CORES * ran:
                continue
            ram = _proc.tree_memory(pids)[1]
            if ran >= LONG_S or ram >= BIG_MB:
                busiest = max(pids, key=cpu.__getitem__)
                heavy.append(
                    {
                        "pid": root,
                        "ctime": ctime,
                        "session": session,
                        "command": _command(busiest),
                        "ran_s": round(ran),
                        "cores": round(total / ran, 1),
                        "ram_mb": ram,
                    }
                )
        self.cpu, self.used = cpu, used
        return heavy


def _command(pid: int) -> str:
    try:
        argv = psutil.Process(pid).cmdline()
    except psutil.Error:
        return "?"
    if not argv:
        return "?"
    argv[0] = os.path.basename(argv[0].replace("\\", "/"))
    return " ".join(" ".join(argv).split())[:200]  # on one line
