"""Operations that change job/queue state. Shared by the CLI, the daemon and
job runners, so most of gpushift keeps working even when the daemon is down."""

from __future__ import annotations

import math
import os
import statistics
import time

from . import _proc, db, paths
from .scheduler import RAM_UNKNOWN_MB, Machine, Req, reorder, simulate

# ---------------------------------------------------------------- helpers


def req_of(j: dict) -> Req:
    """The scheduler's view of a job. ``j["vram_need"]`` (set by plan_inputs)
    makes it packable; ``j["ram_need"]`` is the RAM it is booked at."""
    only = j.get("only_gpus")
    return Req(
        j["id"],
        j["n_gpus"],
        j["slots"],
        bool(j["exclusive"]),
        bool(j["shared"]),
        j.get("vram_need"),
        j.get("ram_need"),
        tuple(only) if only else None,
    )


PACK_MARGIN = 1.15  # learned memory needs get 15% ...
PACK_EXTRA_MB = 256  # ... plus 256 MiB of headroom


def vram_need(con, j: dict) -> int | None:
    """MiB per GPU the job needs: --vram, or learned from the peaks of earlier
    successful runs of the same command. None if unknown."""
    if j.get("vram_mb"):
        return int(j["vram_mb"])
    if j["n_gpus"] < 1 or j["exclusive"] or j["shared"]:
        return None
    rows = con.execute(
        "SELECT peak_vram_mb FROM jobs WHERE state='done' AND command=? AND project IS ? AND peak_vram_mb > 0 "
        "ORDER BY ended_at DESC LIMIT 5",
        (j["command"], j["project"]),
    ).fetchall()
    if not rows:
        return None
    peak = max(r["peak_vram_mb"] for r in rows) / j["n_gpus"]
    return int(peak * PACK_MARGIN + PACK_EXTRA_MB)


def with_margin(peak_mb: int, cap: int | None = None) -> int:
    """The RAM to book for a job seen using ``peak_mb``, at most ``cap``."""
    need = int(peak_mb * PACK_MARGIN + PACK_EXTRA_MB)
    return min(need, cap) if cap else need


def ram_need(con, j: dict, cap: int | None = None) -> int | None:
    """MiB of RAM the job needs at its peak: --ram, or learned from the peaks
    of earlier successful runs of the same command. None if unknown.

    A learned need is at most ``cap`` (what jobs can book here at all, see
    ram_ceiling): the margin must not turn a job that ran here before into one
    that can never start."""
    if j.get("ram_mb"):
        return int(j["ram_mb"])
    rows = con.execute(
        "SELECT peak_ram_mb FROM jobs WHERE state='done' AND command=? AND project IS ? AND peak_ram_mb > 0 "
        "ORDER BY ended_at DESC LIMIT 5",
        (j["command"], j["project"]),
    ).fetchall()
    if not rows:
        return None
    return with_margin(max(r["peak_ram_mb"] for r in rows), cap)


def ram_ceiling(cfg) -> int | None:
    """MiB of RAM jobs could book if no other program used any: RAM minus the
    reserve. None when the RAM check is off or RAM can't be read."""
    if not cfg.ram_aware:
        return None
    try:
        total, _ = _proc.system_memory()
    except Exception:
        return None
    return int(total * (100 - cfg.ram_reserve_perc) / 100)


def job_ram(con) -> dict[int, int]:
    """MiB of RAM each active job used at the daemon's last reading."""
    return {int(k): v for k, v in (db.get_kv(con, "job_ram") or {}).items()}


def ram_booked_total(con, active: list[dict], cap: int | None = None, now: float | None = None) -> int:
    """MiB of RAM the active jobs have booked together."""
    used = job_ram(con)
    total = 0
    for j in active:
        b = ram_booked(ram_need(con, j, cap), j, used.get(j["id"]), now)
        total += RAM_UNKNOWN_MB if b is None else b
    return total


def ram_over(con, active: list[dict], cap: int | None = None) -> list[tuple[dict, int, int]]:
    """Running jobs that use more RAM than they were booked for when they
    started: (job, MiB it uses, MiB it was booked for)."""
    used = job_ram(con)
    out = []
    for j in active:
        mb = used.get(j["id"])
        if j["state"] != "running" or not mb:
            continue
        need = ram_need(con, j, cap)
        booked = RAM_UNKNOWN_MB if need is None else need
        if mb > booked:
            out.append((j, mb, booked))
    return out


def evict_for_ram(con, j: dict, now: float | None = None) -> bool:
    """Stop a running job because the machine is running out of RAM: a
    resumable job is asked to checkpoint and exit, a restartable one is
    stopped. Its runner puts it back at the front of the queue."""
    with db.tx(con):
        ok = db.update(
            con,
            j["id"],
            where_state="running",
            state="evicting",
            evict_requested_at=time.time() if now is None else now,
            evict_why="ram",
        )
    if not ok:
        return False
    if is_resumable(j):
        request_stop(j)
    else:
        _proc.kill_tree(j["pid"], j["pid_ctime"])
    return True


RAM_SETTLE_SECONDS = 1800  # after this long, a running job is booked near the RAM it has used


def ram_booked(need: int | None, j: dict, now_mb: int | None, now: float | None = None) -> int | None:
    """RAM a running job is booked at: its expected need (a job with no known
    need: at least RAM_UNKNOWN_MB, since it may still grow), but never less than
    what it uses now or already used at its peak in this run.

    Once it has run RAM_SETTLE_SECONDS, its peak so far is a good guide: it is
    booked at that peak plus the usual margin, if that is less than its need,
    so a generous --ram or the unknown-job default stops holding RAM it never
    uses."""
    seen = max(now_mb or 0, j.get("peak_ram_mb") or 0)
    if need is None:
        if not seen:
            return None
        need = RAM_UNKNOWN_MB
    if seen and j.get("started_at") and ran(j, now) >= RAM_SETTLE_SECONDS:
        need = min(need, int(seen * PACK_MARGIN + PACK_EXTRA_MB))
    return max(need, seen)


def is_resumable(j: dict) -> bool:
    return bool(j["resumable"]) or paths.resumable_marker(j["id"]).exists()


def request_stop(j: dict) -> None:
    f = paths.stop_file(j["id"])
    f.parent.mkdir(parents=True, exist_ok=True)
    f.touch()
    _proc.terminate(j["pid"], j["pid_ctime"])


def clear_stop(job_id: int) -> None:
    try:
        paths.stop_file(job_id).unlink()
    except FileNotFoundError:
        pass


def ran(j: dict, now: float | None = None) -> float:
    """Seconds the job has actually run, over all attempts. Time spent frozen
    doesn't count."""
    total = j["total_runtime"]
    if j["state"] in db.ACTIVE and j["started_at"]:
        now = time.time() if now is None else now
        frozen = now - j["frozen_at"] if j.get("frozen_at") else 0.0
        total += max(0.0, now - j["started_at"] - (j.get("paused_s") or 0.0) - frozen)
    return total


def unfreeze(j: dict, now: float) -> dict:
    """Fields that end a frozen spell: the time it lasted moves to paused_s."""
    if not j.get("frozen_at"):
        return {"frozen_at": None}
    return {"frozen_at": None, "paused_s": (j.get("paused_s") or 0.0) + now - j["frozen_at"]}


def to_front(con, job_id: int) -> str:
    """Move a queued job to the front of the queue (--priority / `gpushift priority`),
    or right behind the last queued job it waits for (--after)."""
    with db.tx(con):
        queue = db.queued(con)
        if job_id not in [q["id"] for q in queue]:
            cur = db.get_job(con, job_id)
            return f"job {job_id} is {cur['state'] if cur else 'not found'}, not queued"
        job = next(q for q in queue if q["id"] == job_id)
        if _last_dep(queue, job) < 0:
            db.update(con, job_id, position=db.front_position(con), prio=1)
            return f"job {job_id} moved to the front of the queue"
    return move(con, job_id, queue[0]["id"])


def _last_dep(queue: list[dict], job: dict) -> int:
    """Index in the queue of the last job that ``job`` waits for (--after); -1: none."""
    deps = job.get("after_ids") or []
    return max((n for n, j in enumerate(queue) if j["id"] in deps), default=-1)


def requeue_front(con, job_id: int, *, note: str, resume: bool = True, from_states=db.ACTIVE) -> bool:
    """Put an active job back at the head of the queue (eviction / lost runner)."""
    j = db.get_job(con, job_id)
    if j is None:
        return False
    runtime = ran(j)
    return db.update(
        con,
        job_id,
        where_state=from_states,
        state="queued",
        position=db.front_position(con),
        resume=1 if resume else j["resume"],
        evictions=j["evictions"] + (1 if resume else 0),
        total_runtime=runtime,
        gpus=None,
        runner_pid=None,
        runner_ctime=None,
        pid=None,
        pid_ctime=None,
        started_at=None,
        frozen_at=None,
        paused_s=0.0,
        evict_requested_at=None,
        evict_why=None,
        note=note,
    )


# ---------------------------------------------------------------- cancel


def cancel(con, job_id: int) -> str:
    """Cancel a queued or active job. Returns a human-readable result."""
    with db.tx(con):
        j = db.get_job(con, job_id)
        if j is None:
            return f"job {job_id} not found"
        if j["state"] in db.FINAL:
            return f"job {job_id} already {j['state']}"
        if j.get("on_node"):
            # It is another machine's to stop: that machine hears it at its next report.
            db.update(con, job_id, cancel_requested=1)
            return f"job {job_id}: cancel sent to {j['on_node']}"
        if j["state"] == "queued":
            db.update(
                con,
                job_id,
                where_state="queued",
                state="cancelled",
                ended_at=time.time(),
                note="cancelled while queued",
            )
            return f"job {job_id} cancelled (was queued)"
        db.update(con, job_id, cancel_requested=1)
    killed = _proc.kill_tree(j["pid"], j["pid_ctime"])
    if not _proc.alive(j["runner_pid"], j["runner_ctime"]):
        # Nobody left to record the result; do it ourselves.
        with db.tx(con):
            cur = db.get_job(con, job_id)
            db.update(
                con,
                job_id,
                where_state=db.ACTIVE,
                state="cancelled",
                ended_at=time.time(),
                total_runtime=ran(cur),
                note="cancelled",
            )
    return f"job {job_id} cancelled" + (" (process killed)" if killed else "")


# ---------------------------------------------------------------- free / resume


def free(con, soft: bool) -> dict:
    """Stop the queue and free the machine.

    full: resumable jobs are asked to checkpoint and exit, restartable jobs are
          stopped (both are requeued at the front); others are frozen.
    soft: everything is frozen; VRAM stays allocated."""
    now = time.time()
    with db.tx(con):
        prev = db.get_mode(con)
        db.set_kv(con, "mode", "soft" if soft else "free")
        if prev == "normal":
            db.set_kv(con, "mode_since", now)
        jobs = db.active(con)
    rep = {
        "previous_mode": prev,
        "mode": "soft" if soft else "free",
        "evicting": [],
        "restarting": [],
        "frozen": [],
        "pending": [],
    }
    for j in jobs:
        jid = j["id"]
        if j["pid"] is None:
            # Runner has not started the process yet; it checks the mode and
            # freezes the job itself.
            rep["pending"].append(jid)
            continue
        evict = not soft and is_resumable(j)
        if not soft and not evict and j["restartable"] and j["state"] in ("running", "frozen"):
            # Safe to stop and run again: stop it now; its runner puts it back
            # at the front of the queue.
            with db.tx(con):
                ok = db.update(
                    con,
                    jid,
                    where_state=("running", "frozen"),
                    state="evicting",
                    evict_requested_at=now,
                    **unfreeze(j, now),
                )
            if ok:
                _proc.kill_tree(j["pid"], j["pid_ctime"])
                rep["restarting"].append(jid)
            continue
        if j["state"] == "running":
            if evict:
                with db.tx(con):
                    ok = db.update(con, jid, where_state="running", state="evicting", evict_requested_at=now)
                if ok:
                    request_stop(j)
                    rep["evicting"].append(jid)
            else:
                _proc.suspend_tree(j["pid"], j["pid_ctime"])
                with db.tx(con):
                    if db.update(con, jid, where_state="running", state="frozen", frozen_at=now):
                        rep["frozen"].append(jid)
                    else:  # finished meanwhile
                        _proc.resume_tree(j["pid"], j["pid_ctime"])
        elif j["state"] == "frozen":
            if evict:  # soft -> full upgrade: wake it up so it can checkpoint
                with db.tx(con):
                    ok = db.update(
                        con, jid, where_state="frozen", state="evicting", evict_requested_at=now, **unfreeze(j, now)
                    )
                if ok:
                    request_stop(j)
                    _proc.resume_tree(j["pid"], j["pid_ctime"])
                    rep["evicting"].append(jid)
            else:
                rep["frozen"].append(jid)
        elif j["state"] == "evicting":
            rep["evicting"].append(jid)
    return rep


def resume(con) -> dict:
    """Leave free mode."""
    with db.tx(con):
        prev = db.get_mode(con)
        db.set_kv(con, "mode", "normal")
        jobs = db.active(con)
    rep = {"previous_mode": prev, "resumed": [], "evicting": []}
    now = time.time()
    for j in jobs:
        if j["state"] == "frozen":
            clear_stop(j["id"])
            with db.tx(con):
                ok = db.update(
                    con, j["id"], where_state="frozen", state="running", evict_requested_at=None, **unfreeze(j, now)
                )
            if ok:
                _proc.resume_tree(j["pid"], j["pid_ctime"])
                rep["resumed"].append(j["id"])
        elif j["state"] == "evicting":
            rep["evicting"].append(j["id"])
    return rep


def enforce_evict_timeout(con, timeout: int) -> list[int]:
    """Resumable jobs that did not exit in time get frozen instead."""
    now = time.time()
    frozen = []
    mode = db.get_mode(con)
    for j in db.active(con):
        if j["state"] != "evicting" or not j["evict_requested_at"]:
            continue
        if now - j["evict_requested_at"] < timeout:
            continue
        if mode == "normal":
            # User resumed meanwhile (or it was to make room for RAM): let it keep running.
            clear_stop(j["id"])
            with db.tx(con):
                db.update(
                    con, j["id"], where_state="evicting", state="running", evict_requested_at=None, evict_why=None
                )
            continue
        _proc.suspend_tree(j["pid"], j["pid_ctime"])
        with db.tx(con):
            if db.update(
                con,
                j["id"],
                where_state="evicting",
                state="frozen",
                frozen_at=now,
                note=f"did not checkpoint within {timeout}s; frozen instead",
            ):
                frozen.append(j["id"])
            else:
                _proc.resume_tree(j["pid"], j["pid_ctime"])
    return frozen


# ---------------------------------------------------------------- lost runners


def reconcile(con, grace: float = 60.0) -> list[int]:
    """Handle active jobs whose runner process is gone (crash, reboot,
    killed). Resumable jobs are requeued at the front; others fail."""
    now = time.time()
    lost = []
    for j in db.active(con):
        if j["runner_pid"] is None:
            if now - (j["started_at"] or now) < grace:
                continue
        elif _proc.alive(j["runner_pid"], j["runner_ctime"]):
            continue
        _proc.kill_tree(j["pid"], j["pid_ctime"])
        with db.tx(con):
            cur = db.get_job(con, j["id"])
            if cur is None or cur["state"] not in db.ACTIVE or cur["runner_pid"] != j["runner_pid"]:
                continue  # runner finished it, or it was restarted, meanwhile
            if cur["cancel_requested"]:
                db.update(con, j["id"], state="cancelled", ended_at=now, total_runtime=ran(cur, now), note="cancelled")
            elif is_resumable(cur):
                requeue_front(con, j["id"], note="runner lost (crash/reboot); will resume from checkpoint")
            elif cur["restartable"]:
                requeue_front(con, j["id"], note="runner lost (crash/reboot); will run again (restartable)")
            else:
                db.update(
                    con,
                    j["id"],
                    state="failed",
                    ended_at=now,
                    total_runtime=ran(cur, now),
                    note="runner lost (crash/reboot) and job is not resumable; `gpushift retry` to rerun",
                )
        lost.append(j["id"])
    return lost


# ---------------------------------------------------------------- estimates


SPEED_HISTORY = 500  # recent one-GPU runs used to learn how fast each GPU is


def gpu_speeds(con) -> dict[int, float]:
    """How long jobs take on each GPU relative to the GPU most runs used (1.0;
    2.0 = twice as long). Learned from commands that finished on more than one
    GPU; GPUs that share no command with the reference GPU are left out, and
    the result is empty until there are two such GPUs."""
    return _learned(con, "speeds", _learn_speeds)


_cache: dict[str, tuple] = {}


def _learned(con, name: str, learn):
    """learn(con), cached until another job finishes."""
    key = (id(con), tuple(con.execute("SELECT COUNT(*), MAX(ended_at) FROM jobs WHERE state='done'").fetchone()))
    hit = _cache.get(name)
    if hit and hit[0] == key:
        return hit[1]
    _cache[name] = (key, learn(con))
    return _cache[name][1]


ETA_HISTORY = 200  # recent runs with an --eta used to calibrate --eta
ETA_MIN_RUNS = 5  # runs needed before --eta is scaled
ETA_FACTOR_RANGE = (0.25, 4.0)
ETA_MIN_SHARE = 0.1  # runs shorter than this share of their --eta (did next to nothing) don't count
SPAN_MAX_RATIO = 3.0  # a span wider than this (high / low) says nothing: show the estimate alone
LO, MID, HI = 0, 1, 2  # which end of an estimate's span: the middle half of earlier runs


def _span(values: list[float]) -> tuple[float, float, float]:
    """(25th percentile, median, 75th percentile); all the median when the
    spread is wider than SPAN_MAX_RATIO or there are too few values."""
    mid = statistics.median(values)
    if len(values) < ETA_MIN_RUNS:
        return (mid, mid, mid)
    lo, _, hi = statistics.quantiles(values, n=4, method="inclusive")
    lo, hi = min(lo, mid), max(hi, mid)
    return (lo, mid, hi) if lo > 0 and hi / lo <= SPAN_MAX_RATIO else (mid, mid, mid)


def _learn_eta_factors(con) -> dict:
    """Project -> span (_span) of runtime / --eta over its runs; key ``...``
    (Ellipsis): over all projects. Only groups with at least ETA_MIN_RUNS runs."""
    ratios: dict = {...: []}
    for project, t, eta in db.eta_runs(con, ETA_HISTORY):
        if t / eta >= ETA_MIN_SHARE:
            ratios.setdefault(project, []).append(t / eta)
            ratios[...].append(t / eta)
    lo, hi = ETA_FACTOR_RANGE
    return {k: tuple(min(max(x, lo), hi) for x in _span(v)) for k, v in ratios.items() if len(v) >= ETA_MIN_RUNS}


def eta_factors(con, project: str | None) -> tuple[float, float, float]:
    """How long jobs run compared with their --eta (0.7: they finish in 70% of
    it), learned from finished jobs of the same project, else of all projects:
    (low, median, high) of the middle half of them. 1.0 until enough jobs have
    finished."""
    if con is None:
        return (1.0, 1.0, 1.0)
    f = _learned(con, "eta", _learn_eta_factors)
    return f.get(project, f.get(..., (1.0, 1.0, 1.0)))


def eta_factor(con, project: str | None) -> float:
    return eta_factors(con, project)[MID]


def _learn_speeds(con) -> dict[int, float]:
    runs: dict[tuple, dict[int, list[float]]] = {}
    count: dict[int, int] = {}
    for command, project, g, t in db.single_gpu_runs(con, SPEED_HISTORY):
        runs.setdefault((command, project), {}).setdefault(g, []).append(t)
        count[g] = count.get(g, 0) + 1
    if len(count) < 2:
        return {}
    ref = max(count, key=lambda g: (count[g], -g))
    out = {ref: 1.0}
    for g in count:
        ratios = [
            statistics.median(by[g]) / statistics.median(by[ref])
            for by in runs.values()
            if g != ref and g in by and ref in by
        ]
        if ratios:
            out[g] = statistics.median(ratios)
    return out if len(out) > 1 else {}


def placed_gpus(j: dict) -> list[int] | None:
    """The GPUs a job runs on now, or None when it isn't placed (queued)."""
    return j["gpus"] if j["state"] in db.ACTIVE and j.get("gpus") is not None else None


def _runtimes_on(runs: list[tuple[float, list[int]]], gpus: list[int] | None, speeds: dict[int, float]) -> list[float]:
    """Earlier runtimes as they would be on ``gpus``: runs on exactly those GPUs
    if there are any; else, for one GPU with a known speed, the one-GPU runs
    scaled by the speed difference; else all runs."""
    if gpus is not None:
        same = [t for t, g in runs if g == gpus]
        if same:
            return same
        if len(gpus) == 1 and gpus[0] in speeds:
            f = speeds[gpus[0]]
            scaled = [t / speeds[g[0]] * f for t, g in runs if len(g) == 1 and g[0] in speeds]
            if scaled:
                return scaled
    return [t for t, _ in runs]


def duration_span(
    con, j: dict, gpus: list[int] | None = None, speeds: dict[int, float] | None = None
) -> tuple[float, float, float] | None:
    """Expected runtime as (low, median, high): --eta scaled by how long jobs
    ran compared with their --eta before (eta_factors), or learned from earlier
    runs of the same command. low == high when there is no useful span. With
    ``gpus`` (where it runs or would run) and ``speeds`` (gpu_speeds), the
    learned estimate is for those GPUs; without, it is over all GPUs."""
    if j["eta_seconds"]:
        return tuple(float(j["eta_seconds"]) * f for f in eta_factors(con, j.get("project")))
    runs = db.history_runs(con, j["command"], j["project"])
    hist = _runtimes_on(runs, gpus, speeds or {})
    return _span(hist) if hist else None


def expected_duration(
    con, j: dict, gpus: list[int] | None = None, speeds: dict[int, float] | None = None, which: int = MID
) -> float | None:
    """Expected runtime (see duration_span); ``which``: LO, MID or HI end."""
    span = duration_span(con, j, gpus, speeds)
    return None if span is None else span[which]


OVERRUN_MIN_SECONDS = 300.0  # least time left a job past its estimate counts as
OVERRUN_FRACTION = 0.2  # else its time left: this share of how long it has run


def time_left(
    con,
    j: dict,
    now: float | None = None,
    speeds: dict[int, float] | None = None,
    gpus: list[int] | None = None,
    which: int = MID,
) -> float | None:
    """Expected seconds until the job is done (for a queued job: its whole
    remaining run). Counts time it already ran before an eviction. None when
    unknown (no estimate).

    A job past its estimate still gets one, so jobs behind it can keep using
    idle GPUs: the median time left of earlier runs that lasted at least this
    long, or else OVERRUN_FRACTION of how long it has run so far (at least
    OVERRUN_MIN_SECONDS). Most late jobs are only a bit late; the guess grows
    the longer the job keeps overrunning.

    With ``speeds`` (gpu_speeds), the estimate is for the GPUs the job runs on,
    or for ``gpus`` when given (where a queued job would run). ``which``: the
    LO, MID or HI end of the estimate's span."""
    gpus = gpus if gpus is not None else placed_gpus(j) if speeds is not None else None
    dur = expected_duration(con, j, gpus, speeds, which)
    if dur is None:
        return None
    done = ran(j, now)
    left = dur - done
    if left > 0:
        return left
    runs = db.history_runs(con, j["command"], j["project"], limit=50) if con else []
    longer = [h - done for h in _runtimes_on(runs, gpus, speeds or {})]
    longer = [x for x in longer if x > 0]
    return max(statistics.median(longer) if longer else OVERRUN_FRACTION * done, OVERRUN_MIN_SECONDS)


# A running job may be stuck when it is far past its estimate and has gone quiet.
STALL_FACTOR = 3.0  # it has run this many times its estimate ...
STALL_MIN_OVER = 3600.0  # ... and at least this many seconds past it ...
STALL_QUIET = 1800.0  # ... and its log has not changed for this many seconds


def log_quiet(j: dict, now: float | None = None) -> float | None:
    """Seconds since the job last wrote to its log; None without a log."""
    try:
        m = paths.log_file(j["id"]).stat().st_mtime
    except OSError:
        return None
    return max(0.0, (time.time() if now is None else now) - m)


def stall(con, j: dict, now: float | None = None, speeds: dict[int, float] | None = None) -> dict | None:
    """{ran_s, expected_s, quiet_s} when a running job looks stuck (see
    STALL_*), else None. Only a hint: a job can also be silent and slow."""
    if j["state"] != "running":
        return None
    exp = expected_duration(con, j, placed_gpus(j) if speeds is not None else None, speeds)
    if not exp:
        return None
    r = ran(j, now)
    if r < max(STALL_FACTOR * exp, exp + STALL_MIN_OVER):
        return None
    quiet = log_quiet(j, now)
    if quiet is None or quiet < STALL_QUIET:
        return None
    return {"ran_s": r, "expected_s": exp, "quiet_s": quiet}


FAIR_WINDOW = 24 * 3600  # how far back GPU time counts toward a session's share
UNKNOWN_JOB_SECONDS = 600.0  # what a job without an estimate counts as when taking turns


def session_usage(con, now: float) -> dict[str | None, float]:
    """GPU-seconds each session used recently (running jobs included)."""
    usage: dict[str | None, float] = {}
    rows = con.execute(
        "SELECT session, n_gpus, total_runtime, started_at, frozen_at, paused_s, state FROM jobs "
        "WHERE state IN ('running','frozen','evicting') OR ended_at > ?",
        (now - FAIR_WINDOW,),
    )
    for r in rows:
        usage[r["session"]] = usage.get(r["session"], 0.0) + ran(dict(r), now) * max(1, r["n_gpus"])
    return usage


def ordered_queue(con, fair: bool = False, now: float | None = None) -> list[dict]:
    """Queued jobs in the order they get their turn.

    Jobs moved up with --priority and evicted jobs waiting to resume come
    first. With ``fair``, the rest take turns between sessions (your own
    terminal counts as one): the next job comes from the session that has used
    the least GPU time, counting what its earlier picks will use."""
    queued = db.queued(con)
    if not fair:
        return queued  # queue position (--priority and evicted jobs get the front position)
    first = [j for j in queued if j["prio"] or j["resume"]]
    rest = [j for j in queued if not (j["prio"] or j["resume"])]
    if len({j["session"] for j in rest}) < 2:
        return first + rest
    now = time.time() if now is None else now
    usage = session_usage(con, now)
    lanes: dict[str | None, list[dict]] = {}
    for j in rest:
        lanes.setdefault(j["session"], []).append(j)
    order = []
    while lanes:
        # Least GPU time first; on a tie, whoever submitted earlier.
        s = min(lanes, key=lambda k: (usage.get(k, 0.0), lanes[k][0]["position"], lanes[k][0]["id"]))
        j = lanes[s].pop(0)
        if not lanes[s]:
            del lanes[s]
        order.append(j)
        usage[s] = usage.get(s, 0.0) + (time_left(con, j, now) or UNKNOWN_JOB_SECONDS) * max(1, j["n_gpus"])
    return first + order


def waiting_for(con, queued: list[dict]) -> dict[int, set[int]]:
    """Queued job id -> the jobs it still waits for (--after): those that are
    queued or running. Jobs that wait for nothing are left out."""
    deps = {j["id"]: set(j.get("after_ids") or []) for j in queued if j.get("after_ids")}
    ids = set().union(*deps.values()) if deps else set()
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    open_ = {
        r["id"]
        for r in con.execute(
            f"SELECT id FROM jobs WHERE id IN ({marks}) AND state NOT IN ('done','failed','cancelled')", list(ids)
        )
    }
    return {i: d & open_ for i, d in deps.items() if d & open_}


def cancel_orphans(con) -> list[tuple[int, int, str]]:
    """Cancel queued jobs that wait for a job which failed or was cancelled:
    they would wait forever. Returns (job, the job it waited for, its state)."""
    out = []
    with db.tx(con):
        for j in db.unassigned(con):
            for dep in j.get("after_ids") or []:
                d = con.execute("SELECT state FROM jobs WHERE id=?", (dep,)).fetchone()
                if d is None or d["state"] in ("failed", "cancelled"):
                    state = d["state"] if d else "gone"
                    db.update(
                        con,
                        j["id"],
                        where_state="queued",
                        state="cancelled",
                        ended_at=time.time(),
                        note=f"not run: job {dep}, which it waited for, {state if state != 'gone' else 'no longer exists'}",
                    )
                    out.append((j["id"], dep, state))
                    break
    return out


def per_gpu_durations(
    con, queued: list[dict], gpus: list[int], speeds: dict[int, float], now: float, which: int = MID
) -> dict:
    """Queued one-GPU job id -> GPU -> expected seconds on that GPU, for jobs
    whose estimate depends on the GPU (learned, not --eta)."""
    out = {}
    for j in queued:
        if j["n_gpus"] != 1 or j["eta_seconds"] or len(gpus) < 2:
            continue
        by = {g: time_left(con, j, now, speeds, gpus=[g], which=which) for g in gpus}
        if len(set(by.values())) > 1:
            out[j["id"]] = by
    return out


def plan_inputs(con, now: float | None = None, fair: bool = False, gpus: list[int] = (), which: int = MID):
    """Running jobs, queued jobs (in queue order), the time estimates the
    scheduler uses, what queued jobs still wait for (--after), and queued jobs'
    estimates per GPU (``gpus``: the machine's GPUs). ``which``: use the LO,
    MID or HI end of every estimate."""
    now = time.time() if now is None else now
    active, queued = db.active(con), ordered_queue(con, fair, now)
    used, cap = job_ram(con), db.get_kv(con, "ram_max")
    for j in active + queued:
        j["vram_need"] = vram_need(con, j)
        j["ram_need"] = ram_need(con, j, cap)
    for j in active:
        j["ram_need"] = ram_booked(j["ram_need"], j, used.get(j["id"]), now)
    running = [(req_of(j), j["gpus"] or []) for j in active]
    speeds = gpu_speeds(con)
    remaining = {j["id"]: time_left(con, j, now, speeds, which=which) for j in active}
    durations = {j["id"]: time_left(con, j, now, which=which) for j in queued}
    per_gpu = per_gpu_durations(con, queued, list(gpus), speeds, now, which)
    return running, queued, remaining, durations, waiting_for(con, queued), per_gpu


def decide(con, machine: Machine, guard: bool, fair: bool = False, slack: float = 0.0, now: float | None = None):
    """The order the queue runs in: queue order, possibly with one job moved to
    the front when that saves waiting overall (see scheduler.reorder).

    Returns (running, queued in that order, remaining, durations, Reorder,
    waiting, per_gpu) where waiting maps jobs that may not start yet to what
    they wait for and per_gpu holds queued jobs' estimates per GPU."""
    now = time.time() if now is None else now
    running, queued, remaining, durations, waiting, per_gpu = plan_inputs(con, now, fair, machine.gpus)
    args, kw = _reorder_args(con, queued, running, remaining, durations, machine, guard, slack, now, waiting, per_gpu)
    res = reorder(*args, **kw)
    by_id = {j["id"]: j for j in queued}
    return running, [by_id[i] for i in res.order], remaining, durations, res, waiting, per_gpu


def _reorder_args(con, queued, running, remaining, durations, machine, guard, slack, now, waiting, per_gpu):
    promised = db.get_kv(con, "reorder_limits") or {}
    return (
        [(req_of(j), durations[j["id"]]) for j in queued],
        [(r, g, remaining[r.id]) for r, g in running],
        machine,
        guard,
    ), dict(
        slack=slack,
        pinned={j["id"] for j in queued if j["prio"] or j["resume"]},
        limits={int(k): v - now for k, v in promised.items()},
        after=waiting,
        per_gpu=per_gpu,
    )


def queue_and_starts(
    con, cfg, plan_out: dict | None = None, spans_out: dict | None = None
) -> tuple[list[dict], dict[int, float | None]]:
    """Queued jobs in the order they are expected to start, and job id ->
    estimated start (unix time; None = unknown). Each queued job gets
    ``waiting_for`` (ids, --after). plan_out, if given, is filled with job id ->
    (start, gpus, end or None) in unix time for every job the forecast places.
    spans_out, if given, is filled with job id -> (earliest, latest) start when
    every job runs as short or as long as the middle half of earlier runs did
    (only jobs where these differ)."""
    if db.get_mode(con) != "normal":
        queued = ordered_queue(con, cfg.fair_share)
        waiting = waiting_for(con, queued)
        for j in queued:
            j["waiting_for"] = sorted(waiting.get(j["id"], ()))
        return queued, {j["id"]: None for j in queued}
    now = time.time()
    machine = live_machine(cfg, con)
    running, queued, remaining, durations, waiting, per_gpu = plan_inputs(con, now, cfg.fair_share, machine.gpus)
    args, kw = _reorder_args(
        con,
        queued,
        running,
        remaining,
        durations,
        machine,
        cfg.starvation_guard,
        cfg.reorder_slack,
        now,
        waiting,
        per_gpu,
    )
    out: dict = {}
    off = simulate(*args, **kw, out=out)
    if spans_out is not None:
        ends = [off]
        for which in (LO, HI):
            r2, q2, rem2, dur2, wait2, pg2 = plan_inputs(con, now, cfg.fair_share, machine.gpus, which)
            a2, kw2 = _reorder_args(
                con, q2, r2, rem2, dur2, machine, cfg.starvation_guard, cfg.reorder_slack, now, wait2, pg2
            )
            ends.append(simulate(*a2, **kw2))
        for i, v in off.items():
            known = [e[i] for e in ends if e.get(i) is not None]
            if v is not None and len(known) == 3 and max(known) - min(known) >= 60:
                spans_out[i] = (now + min(known), now + max(known))
    if plan_out is not None:
        for i, (start, gpus, end) in out.items():
            plan_out[i] = (now + start, gpus, None if end is None else now + end)
    est = {k: (now + v if v is not None else None) for k, v in off.items()}
    for j in queued:
        j["waiting_for"] = sorted(waiting.get(j["id"], ()))
    turn = {j["id"]: n for n, j in enumerate(queued)}
    for j in queued:
        j["turn"] = turn[j["id"]] + 1
    queued.sort(key=lambda j: (est[j["id"]] is None, est[j["id"]] or 0.0, turn[j["id"]]))
    return queued, est


def order_problem(queue: list[dict], order: list[int]) -> str | None:
    """Why this queue order is not allowed, or None: a job may not be put
    ahead of a queued job it waits for (--after)."""
    pos = {i: n for n, i in enumerate(order)}
    for j in queue:
        for dep in j.get("after_ids") or []:
            if dep in pos and j["id"] in pos and pos[dep] > pos[j["id"]]:
                return f"job {j['id']} waits for job {dep} (--after), so it can't go ahead of it"
    return None


def move(con, job_id: int, before: int | None) -> str:
    """Move a queued job to just before another queued job (None: to the end).
    A job that waits for another one (--after) goes no higher than right behind
    it. A job moved up is pinned like --priority (later reordering never pushes
    it back); a job moved down loses that."""
    with db.tx(con):
        queue = db.queued(con)
        ids = [j["id"] for j in queue]
        if job_id not in ids:
            j = db.get_job(con, job_id)
            return f"job {job_id} is {j['state'] if j else 'not found'}, not queued"
        if before is not None and before not in ids:
            return f"job {before} is not queued"
        if before == job_id:
            return f"job {job_id} stays where it is"
        old = ids.index(job_id)
        rest = [j for j in queue if j["id"] != job_id]
        at = len(rest) if before is None else next(i for i, j in enumerate(rest) if j["id"] == before)
        dep = _last_dep(rest, queue[old])
        behind = rest[dep]["id"] if at <= dep else None
        if behind is not None:
            at = dep + 1
            if at == old:
                return f"job {job_id} is already right behind job {behind}, which it waits for (--after)"
        order = [j["id"] for j in rest]
        order.insert(at, job_id)
        problem = order_problem(queue, order)
        if problem:
            return problem
        lo = rest[at - 1]["position"] if at > 0 else None
        hi = rest[at]["position"] if at < len(rest) else None
        if lo is not None and hi is not None and hi - lo < 1e-6:
            # Positions have been halved too often: renumber the queue first.
            for n, j in enumerate(rest):
                j["position"] = float(n)
                db.update(con, j["id"], position=j["position"])
            lo, hi = (float(at - 1) if at > 0 else None), (float(at) if at < len(rest) else None)
        if lo is None and hi is None:
            pos = 0.0
        elif lo is None:
            pos = hi - 1.0
        elif hi is None:
            pos = lo + 1.0
        else:
            pos = (lo + hi) / 2
        up = at < old
        db.update(con, job_id, position=pos, prio=1 if up else 0)
    if behind is not None:
        return f"job {job_id} moved to right behind job {behind}, which it waits for (--after)"
    where = "the end" if before is None else f"before job {before}"
    return f"job {job_id} moved to {where}"


def promise(con, res, now: float) -> None:
    """Remember the latest start each job was promised when a job jumped ahead,
    so later reorders cannot push it back further. Forget jobs no longer queued."""
    old = {int(k): v for k, v in (db.get_kv(con, "reorder_limits") or {}).items()}
    queued = set(res.order)
    new = {k: v for k, v in old.items() if k in queued}
    for i, off in (res.limits or {}).items():
        new[i] = min(new.get(i, math.inf), now + off)
    if new != old:
        db.set_kv(con, "reorder_limits", {str(k): v for k, v in new.items()} or None)


def machine_from_config(
    cfg,
    mem_ok: set[int] | None = None,
    capacity: dict[int, int] | None = None,
    ram: int | None = None,
    ram_max: int | None = None,
) -> Machine:
    return Machine(
        list(cfg.gpus),
        cfg.shared_gpu,
        cfg.slots,
        mem_ok,
        capacity if cfg.packing else None,
        ram if cfg.ram_aware else None,
        ram_max if cfg.ram_aware else None,
    )


def ram_capacity(total_mb: int, used_mb: int, job_ram: dict[int, int], reserve_perc: int) -> int:
    """MiB of RAM gpushift jobs may book: total RAM minus what programs outside
    gpushift use (RAM in use minus everything the jobs hold resident, mapped
    files included) minus the reserve."""
    outside = max(0, used_mb - sum(job_ram.values()))
    return max(0, int(total_mb * (100 - reserve_perc) / 100) - outside)


def pack_capacity(live, job_vram: dict[int, int], active: list[dict]) -> dict[int, int] | None:
    """MiB per GPU that packed jobs may book: total memory minus what programs
    outside gpushift use (measured use minus gpushift jobs' own use). None if unknown."""
    if not live:
        return None
    ours: dict[int, float] = {}
    for j in active:
        if j["gpus"] and j["id"] in job_vram:
            for g in j["gpus"]:
                ours[g] = ours.get(g, 0.0) + job_vram[j["id"]] / len(j["gpus"])
    return {g.index: int(g.mem_total - max(0.0, g.mem_used - ours.get(g.index, 0.0))) for g in live}


def mem_ok(cfg, live) -> set[int] | None:
    """GPUs whose free memory passes gpu_free_perc (None if unknown)."""
    if not live:
        return None
    known = {g.index: g for g in live}
    return {i for i in cfg.gpus if i not in known or known[i].free_perc >= cfg.gpu_free_perc}


GPU_READING_MAX_AGE = 10.0  # seconds a reading stored by the daemon counts as current


def gpu_readings(con=None) -> list:
    """Current GPU readings. Taken from the daemon's last poll when it is
    recent, so status and the dashboard don't run nvidia-smi (~0.1 s, and
    work for the driver) on every refresh."""
    from . import gpus

    con = con or db.connect()
    at = db.get_kv(con, "gpu_state_at")
    stored = db.get_kv(con, "gpu_state")
    if at and stored is not None and time.time() - at < GPU_READING_MAX_AGE:
        return [gpus.GPU(**g) for g in stored]
    try:
        return gpus.query()
    except gpus.GPUQueryError:
        return []


def cpu_reading(con) -> dict | None:
    """The daemon's last CPU/RAM reading (see cpustat), if it is recent."""
    r = db.get_kv(con, "cpu_state")
    return r if r and time.time() - r.get("at", 0) < GPU_READING_MAX_AGE else None


def live_machine(cfg, con=None) -> Machine:
    con = con or db.connect()
    return machine_from_config(
        cfg, mem_ok(cfg, gpu_readings(con)), _daemon_capacity(con), daemon_ram(con), db.get_kv(con, "ram_max")
    )


def daemon_ram(con) -> int | None:
    """The RAM budget the daemon measured last, if recent (None: unknown, so
    estimates don't hold jobs back on a stale reading)."""
    at = db.get_kv(con, "ram_capacity_at")
    return db.get_kv(con, "ram_capacity") if at and time.time() - at < GPU_READING_MAX_AGE else None


def _daemon_capacity(con) -> dict[int, int] | None:
    """The packing capacity the daemon measured last (so `status` estimates
    match what the daemon will do)."""
    cap = db.get_kv(con, "pack_capacity")
    return {int(k): v for k, v in cap.items()} if cap else None


def filtered_env() -> dict[str, str]:
    """The submitter's environment, minus per-session secrets."""
    drop_prefixes = ("CLAUDE_CODE_MESSAGING_",)
    return {k: v for k, v in os.environ.items() if not k.startswith(drop_prefixes)}
