"""Pure scheduling logic: presets -> resource requests, which queued jobs can
start now, and a simulation for estimated start times. No I/O here.

Resource model
--------------
* Slots: a machine-wide concurrency budget (``slots`` in the config).
* GPUs: a non-shared job claims its GPUs exclusively. ``--light`` jobs share
  the configured shared GPU with each other, but never with a non-shared job
  (so a light eval cannot OOM a training run). If a non-shared job holds the
  shared GPU, light jobs use an idle GPU instead of waiting; if light jobs
  already share it, the next one takes an idle GPU if there is one.
* ``--exclusive`` needs every slot, i.e. nothing else may run.
* RAM (when the machine reports a budget): a job starts only if its expected
  peak RAM fits beside what running jobs have booked. Jobs with no known need
  count as RAM_UNKNOWN_MB.

Starvation guard (in-order head with reservations)
--------------------------------------------------
* A waiting multi-GPU or exclusive job holds back every job behind it.
* A waiting 1-GPU job holds back the GPU jobs behind it; CPU jobs may pass.
* A job waiting for RAM holds back every job behind it (they all take RAM).
* A held-back job may still start on idle resources if it fits now and its
  expected duration says it ends before the waiting job could start anyway
  (when the running jobs it waits for are expected to end). Jobs without an
  estimate, or waiting on jobs without one, are simply held back.
* A job that wouldn't fit even on an idle machine right now (programs outside
  gpushift use the GPU memory it needs) holds nothing back until it would.
* Jobs pinned to GPUs (``--gpu``, Req.only) run only there. While only pinned
  jobs wait, a held-back job on other GPUs may start if it could never keep
  them from starting (it would leave them enough slots and RAM), see interferes().
Without the guard, any job that fits may start, like task-spooler.

Dependencies (--after)
----------------------
A job that waits for other jobs to finish is not considered at all until they
have: it neither starts nor holds anything back. The forecast lets it in once
the jobs it waits for are expected to end.

Reordering (reorder)
--------------------
Before jobs start, a job that fits now may be moved to the front with the next
jobs of the same size, if the forecast says that cuts the total waiting and no
job starts much later than in queue order (see reorder()).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

PRESETS = ("light", "one", "two", "exclusive", "cpu")


class PresetError(ValueError):
    pass


@dataclass(frozen=True)
class Req:
    id: int
    n_gpus: int
    slots: int
    exclusive: bool = False
    shared: bool = False
    vram: int | None = None  # MiB needed per GPU, if known (makes the job packable)
    ram: int | None = None  # MiB of RAM it needs at its peak (None: unknown, counts as RAM_UNKNOWN_MB)
    only: tuple[int, ...] | None = None  # the GPUs it may run on (--gpu); None = any

    def allowed(self, gpus: list[int]) -> list[int]:
        return gpus if self.only is None else [g for g in gpus if g in self.only]

    @property
    def barrier(self) -> bool:
        return self.exclusive or self.n_gpus >= 2

    @property
    def uses_gpu(self) -> bool:
        return self.n_gpus > 0 or self.shared


@dataclass
class Machine:
    gpus: list[int]
    shared_gpu: int | None
    slots: int
    mem_ok: set[int] | None = None  # GPUs whose free memory passes the threshold; None = all
    # MiB per GPU that packed jobs may book (memory minus use outside gpushift);
    # None turns packing off.
    capacity: dict[int, int] | None = None
    # MiB of RAM gpushift jobs may book in total (RAM minus use outside
    # gpushift minus a reserve); None turns the RAM check off.
    ram: int | None = None
    # MiB of RAM jobs could book if no other program used any (RAM minus the
    # reserve): a job that needs more can never start here. None = unknown.
    ram_max: int | None = None


RAM_UNKNOWN_MB = 2048  # RAM a job with no known need is booked at


def ram_of(req: Req) -> int:
    return req.ram if req.ram is not None else RAM_UNKNOWN_MB


def preset_requirements(
    preset: str,
    n_gpus_total: int,
    total_slots: int,
    *,
    gpus: int | None = None,
    slots: int | None = None,
) -> dict:
    """Translate a preset (plus optional --gpus/--slots overrides) into a
    resource request. Raises PresetError for impossible requests."""
    if preset not in PRESETS:
        raise PresetError(f"unknown preset {preset!r}; choose one of {', '.join(PRESETS)}")
    if preset == "light":
        req = dict(n_gpus=1, slots=1, exclusive=False, shared=True)
    elif preset == "one":
        req = dict(n_gpus=1, slots=2, exclusive=False, shared=False)
    elif preset == "two":
        req = dict(n_gpus=n_gpus_total, slots=2, exclusive=False, shared=False)
    elif preset == "exclusive":
        req = dict(n_gpus=n_gpus_total, slots=total_slots, exclusive=True, shared=False)
    else:  # cpu
        req = dict(n_gpus=0, slots=1, exclusive=False, shared=False)

    if gpus is not None:
        if preset in ("light", "exclusive"):
            raise PresetError(f"--gpus cannot be combined with --{preset}")
        req["n_gpus"] = gpus
    if slots is not None:
        if preset == "exclusive":
            raise PresetError("--slots cannot be combined with --exclusive")
        req["slots"] = slots

    if n_gpus_total == 0 and (preset in ("light", "one", "two") or req["n_gpus"] > 0):
        raise PresetError("no GPUs available to gpushift (CPU-only mode); use --cpu")
    if req["n_gpus"] > n_gpus_total:
        raise PresetError(f"job needs {req['n_gpus']} GPUs but gpushift can only use {n_gpus_total}")
    if req["slots"] < 1:
        raise PresetError("--slots must be >= 1")
    # A job may never need more slots than exist, or it could never start.
    req["slots"] = min(req["slots"], total_slots)
    return req


class Usage:
    """Resources taken by running jobs."""

    def __init__(self, m: Machine):
        self.m = m
        self.slots = 0
        self.ram = 0  # MiB booked by running jobs
        self.count = 0
        self.heavy: set[int] = set()  # GPUs held whole by one job
        self.light: dict[int, int] = {}  # GPU -> number of --light jobs on it
        self.packed: dict[int, int] = {}  # GPU -> MiB booked by packed jobs
        self.exclusive = False

    def packable(self, req: Req) -> bool:
        """Jobs with a known memory need share GPUs with each other; they use
        1 slot, since sharing a GPU is the point."""
        return req.vram is not None and self.m.capacity is not None and not req.exclusive and not req.shared

    def cost(self, req: Req) -> int:
        return 1 if self.packable(req) and req.n_gpus > 0 else req.slots

    def add(self, req: Req, gpus: list[int]) -> None:
        self.slots += self.cost(req)
        self.ram += ram_of(req)
        self.count += 1
        self.exclusive = self.exclusive or req.exclusive
        for g in gpus:
            if req.shared:
                self.light[g] = self.light.get(g, 0) + 1
            elif self.packable(req):
                self.packed[g] = self.packed.get(g, 0) + req.vram
            else:
                self.heavy.add(g)

    def ram_short(self, req: Req) -> bool:
        """Whether the RAM running jobs have booked leaves too little for req."""
        return self.m.ram is not None and self.ram + ram_of(req) > self.m.ram

    def fit(self, req: Req) -> list[int] | None:
        """GPUs to give this job if it can start now, else None."""
        m = self.m
        if self.exclusive or self.slots + self.cost(req) > m.slots:
            return None
        if self.ram_short(req):
            return None
        if req.exclusive:
            if self.count:
                return None
            if m.mem_ok is not None and any(g not in m.mem_ok for g in m.gpus):
                return None
            return list(m.gpus)
        gpus = req.allowed(m.gpus)
        if req.shared:
            g = m.shared_gpu
            if g is None:
                return None
            if g in gpus and g not in self.heavy and g not in self.packed:
                # Light jobs already share it: an idle GPU runs this one faster.
                # (A GPU job waiting ahead holds this one back anyway, see plan().)
                if self.light.get(g):
                    idle = [
                        h
                        for h in gpus
                        if h != g
                        and h not in self.heavy
                        and h not in self.packed
                        and not self.light.get(h)
                        and (m.mem_ok is None or h in m.mem_ok)
                    ]
                    if idle:
                        return idle[:1]
                return [g]
            # Shared GPU taken by a non-light job (or not one this job may use):
            # use another GPU that only light jobs are on, else an idle one.
            spare = [
                h
                for h in gpus
                if h not in self.heavy
                and h not in self.packed
                and (self.light.get(h) or m.mem_ok is None or h in m.mem_ok)
            ]
            spare.sort(key=lambda h: (not self.light.get(h), h))
            return spare[:1] or None
        if req.n_gpus == 0:
            return []
        if self.packable(req):
            cap = m.capacity or {}
            fits = [
                g
                for g in gpus
                if g not in self.heavy and not self.light.get(g) and self.packed.get(g, 0) + req.vram <= cap.get(g, 0)
            ]
            # Fill GPUs that are already shared first (tightest fit), so whole
            # GPUs stay free for jobs that need one; keep the --light GPU for last.
            fits.sort(key=lambda g: (g not in self.packed, g == m.shared_gpu, cap.get(g, 0) - self.packed.get(g, 0), g))
            return sorted(fits[: req.n_gpus]) if len(fits) >= req.n_gpus else None
        free = [
            g
            for g in gpus
            if g not in self.heavy
            and g not in self.packed
            and not self.light.get(g)
            and (m.mem_ok is None or g in m.mem_ok)
        ]
        # Keep the shared GPU for light jobs when another GPU will do.
        free.sort(key=lambda g: (g == m.shared_gpu, g))
        if len(free) < req.n_gpus:
            return None
        return sorted(free[: req.n_gpus])


def _gb(mb: float) -> str:
    return f"{mb / 1024:.1f} GB"


def too_big(req: Req, machine: Machine) -> bool:
    """Whether ``req`` needs more RAM than jobs can ever book on this machine,
    so that no program closing would let it start."""
    return machine.ram is not None and machine.ram_max is not None and ram_of(req) > machine.ram_max


def ram_never(req: Req, machine: Machine) -> str | None:
    """Why RAM alone keeps ``req`` from starting even if no other gpushift job
    ran; None if it doesn't."""
    if too_big(req, machine):
        return f"needs {_gb(ram_of(req))} RAM, more than the {_gb(machine.ram_max)} this machine has for jobs"
    if machine.ram is not None and ram_of(req) > machine.ram:
        return f"needs {_gb(ram_of(req))} RAM, but jobs may use only {_gb(machine.ram)} in total"
    return None


def never_fits(req: Req, machine: Machine) -> str | None:
    """Why ``req`` could not start even if no other gpushift job ran, given the
    RAM and GPU memory that programs outside gpushift leave; None if it could.
    Such a job waits until those programs free memory (or, when it needs more
    RAM than the machine has for jobs, for good)."""
    why = ram_never(req, machine)
    if why:
        return why
    gpus = req.allowed(machine.gpus)
    if req.only is not None and len(gpus) < max(req.n_gpus, 1):
        return f"is pinned to GPU {', '.join(map(str, req.only))}, which gpushift does not use"
    idle = Usage(Machine(machine.gpus, machine.shared_gpu, machine.slots, None, machine.capacity, machine.ram))
    if idle.packable(req) and req.n_gpus > 0:
        most = max(((machine.capacity or {}).get(g, 0) for g in gpus), default=0)
        on = f"GPU {', '.join(map(str, req.only))}" if req.only is not None else "a GPU"
        if req.vram > most:
            return f"needs {_gb(req.vram)} GPU memory, but at most {_gb(most)} is free on {on}"
    if idle.fit(req) is None:
        return "does not fit this machine"
    return None


PerGpu = dict[int, dict[int, float | None]]  # job id -> GPU -> expected seconds on that GPU


def on_gpus(per_gpu: PerGpu | None, job_id: int, gpus: list[int], default: float | None) -> float | None:
    """A job's expected seconds on these GPUs: from ``per_gpu`` for a one-GPU
    placement it has an estimate for, else ``default``."""
    if per_gpu and len(gpus) == 1:
        d = per_gpu.get(job_id, {}).get(gpus[0])
        if d is not None:
            return d
    return default


def once_ended(machine: Machine, ends: list[tuple[Req, list[int], float | None]]) -> Machine:
    """The machine as it will be when the jobs in ``ends`` are gone: their GPUs
    count as having free memory. (mem_ok measures all memory in use, including
    what those jobs hold; without this, a job waiting for a GPU that light jobs
    fill would look as if it could never start, and hold nothing back.)"""
    if machine.mem_ok is None:
        return machine
    return replace(machine, mem_ok=machine.mem_ok | {g for _, gpus, _ in ends for g in gpus})


def reservation(req: Req, ends: list[tuple[Req, list[int], float | None]], machine: Machine) -> float:
    """Seconds from now until ``req`` could start, if the jobs in ``ends``
    (req, gpus, expected seconds left; None = unknown) end as expected and
    nothing else starts. math.inf when it depends on a job with no estimate."""
    order = sorted(ends, key=lambda e: math.inf if e[2] is None else e[2])
    machine = once_ended(machine, ends)
    for k in range(len(order) + 1):
        u = Usage(machine)
        for r, g, _ in order[k:]:
            u.add(r, g)
        if u.fit(req) is not None:
            if k == 0:
                return 0.0
            left = order[k - 1][2]
            return math.inf if left is None else left
    return math.inf


INTERFERE_MAX_RUNNING = 10  # past this many running jobs, assume a job could get in the way


def interferes(
    req: Req, gpus: list[int], waiter: Req, ends: list[tuple[Req, list[int], float | None]], machine: Machine
) -> bool:
    """Whether running ``req`` on ``gpus`` could ever keep ``waiter`` from
    starting, whatever order the jobs in ``ends`` finish in.

    Only a waiter pinned to GPUs that req does not use can be shown safe (it
    then only competes for slots and RAM, checked for every set of jobs still
    running); for any other waiter this answers True, which keeps the guard's
    usual rule (req must end before the waiter could start)."""
    if waiter.only is None or req.exclusive or waiter.exclusive or set(gpus) & set(waiter.allowed(machine.gpus)):
        return True
    if len(ends) > INTERFERE_MAX_RUNNING:
        return True
    machine = once_ended(machine, ends)
    for mask in range(1 << len(ends)):
        u = Usage(machine)
        for i, (r, g, _) in enumerate(ends):
            if mask >> i & 1:
                u.add(r, g)
        if u.fit(waiter) is None:
            continue
        u.add(req, gpus)
        if u.fit(waiter) is None:
            return True
    return False


def plan(
    queued: list[Req],
    running: list[tuple[Req, list[int]]],
    machine: Machine,
    guard: bool = True,
    durations: dict[int, float | None] | None = None,
    remaining: dict[int, float | None] | None = None,
    per_gpu: PerGpu | None = None,
) -> list[tuple[int, list[int]]]:
    """Which queued jobs (in queue order) start now, and on which GPUs.

    durations (queued job id -> expected seconds) and remaining (running job
    id -> expected seconds left) let held-back jobs use idle resources when
    they will be done before the job holding them back could start. Without
    them, held-back jobs wait. per_gpu refines durations by where a job lands
    (GPUs differ in speed)."""
    durations = durations or {}
    remaining = remaining or {}
    u = Usage(machine)
    ends: list[tuple[Req, list[int], float | None]] = []
    for req, gpus in running:
        u.add(req, gpus)
        ends.append((req, gpus, remaining.get(req.id)))
    idle = Usage(once_ended(machine, ends))  # the machine with no jobs on it
    starts: list[tuple[int, list[int]]] = []
    barrier_waiting = gpu_waiting = False
    deadline = math.inf  # held-back jobs must be done by then
    waiters: list[Req] = []  # the jobs holding the others back

    def start(req: Req, g: list[int]) -> None:
        u.add(req, g)
        ends.append((req, g, on_gpus(per_gpu, req.id, g, durations.get(req.id))))
        starts.append((req.id, g))

    for req in queued:
        g = u.fit(req)
        if guard and (barrier_waiting or (gpu_waiting and req.uses_gpu)):
            dur = None if g is None else on_gpus(per_gpu, req.id, g, durations.get(req.id))
            if g is not None and (
                (dur is not None and dur <= deadline < math.inf)
                or not any(interferes(req, g, w, ends, machine) for w in waiters)
            ):
                start(req, g)
            continue
        if g is None:
            # A job that wouldn't fit even with no jobs running (programs outside
            # gpushift hold the memory it needs) holds nothing back: waiting for
            # the queue to empty wouldn't help it.
            short = u.ram_short(req)
            if guard and (req.barrier or req.uses_gpu or short) and idle.fit(req) is not None:
                deadline = min(deadline, reservation(req, ends, machine))
                waiters.append(req)
                # Every job takes RAM, so one waiting for RAM holds back all of them.
                barrier_waiting = barrier_waiting or req.barrier or short
                gpu_waiting = gpu_waiting or req.uses_gpu
            continue
        start(req, g)
    return starts


def simulate(
    queued: list[tuple[Req, float | None]],
    running: list[tuple[Req, list[int], float | None]],
    machine: Machine,
    guard: bool = True,
    *,
    slack: float = 0.0,
    pinned: set[int] | frozenset[int] = frozenset(),
    limits: dict[int, float] | None = None,
    after: dict[int, set[int]] | None = None,
    out: dict[int, tuple[float, list[int], float | None]] | None = None,
    per_gpu: PerGpu | None = None,
) -> dict[int, float | None]:
    """Estimated start offset (seconds from now) for each queued job.

    queued:  (req, expected duration or None) in queue order
    running: (req, gpus, expected remaining seconds or None)
    None means unknown (a job ahead of it has no runtime estimate).
    machine.mem_ok (GPUs busy outside gpushift) only applies to "now"; later
    rounds optimistically assume that external usage is gone. The RAM budget
    (machine.ram) is assumed to stay as it is.
    slack > 0: at every point where jobs start, apply reorder() as the daemon
    would (with ``pinned`` and promised ``limits``).
    after:   job id -> ids of queued/running jobs it waits for (--after).
    out:     if given, filled with job id -> (start, gpus, end or None).
    per_gpu: job id -> GPU -> expected seconds there, for jobs whose run time
             depends on which GPU they get."""
    m = Machine(machine.gpus, machine.shared_gpu, machine.slots, None, machine.capacity, machine.ram)
    first = True
    t = 0.0
    act = [(r, g, (rem if rem is not None else math.inf)) for r, g, rem in running]
    pending = list(queued)
    promised = dict(limits or {})
    after = after or {}
    finished: set[int] = set()
    est: dict[int, float | None] = {r.id: None for r, _ in queued}
    # Each round either finishes or starts at least one job, so this bound holds.
    for _ in range(2 * (len(pending) + len(act)) + 2):
        if not pending:
            break
        mach = machine if first else m
        now_running = [(r, g, None if e == math.inf else e - t) for r, g, e in act]
        waiting = {i: deps - finished for i, deps in after.items() if deps - finished}
        res = None
        if slack > 0:
            res = reorder(
                pending,
                now_running,
                mach,
                guard,
                slack=slack,
                pinned=pinned,
                limits={k: v - t for k, v in promised.items()},
                after=waiting,
                per_gpu=per_gpu,
            )
            pos = {i: n for n, i in enumerate(res.order)}
            pending.sort(key=lambda q: pos[q[0].id])
        ready = [(r, d) for r, d in pending if r.id not in waiting]
        starts = dict(
            plan(
                [r for r, _ in ready],
                [(r, g) for r, g, _ in act],
                mach,
                guard,
                durations={r.id: d for r, d in ready},
                remaining={r.id: rem for r, _, rem in now_running},
                per_gpu=per_gpu,
            )
        )
        if res is not None and any(i in starts for i in res.moved):
            for i, off in res.limits.items():
                promised[i] = min(promised.get(i, math.inf), t + off)
        first = False
        still = []
        for r, dur in pending:
            if r.id in starts:
                est[r.id] = t
                dur = on_gpus(per_gpu, r.id, starts[r.id], dur)
                act.append((r, starts[r.id], t + dur if dur is not None else math.inf))
                if out is not None:
                    out[r.id] = (t, starts[r.id], t + dur if dur is not None else None)
            else:
                still.append((r, dur))
        pending = still
        if not pending:
            break
        finite = [e for _, _, e in act if e != math.inf]
        if not finite:
            break
        t = min(finite)
        finished.update(r.id for r, _, e in act if e <= t)
        act = [a for a in act if a[2] > t]
    return est


REORDER_WINDOW = 10  # how far down the queue to look for jobs to run first
REORDER_MIN_GAIN = 60.0  # seconds of total waiting a reorder must save


@dataclass
class Reorder:
    order: list[int]  # job ids in the order to plan with
    est: dict[int, float | None]  # estimated start offsets in that order
    moved: list[int] = field(default_factory=list)  # jobs moved to the front
    passed: list[int] = field(default_factory=list)  # jobs they run ahead of
    gain: float = 0.0  # seconds of waiting saved, summed over all jobs
    limits: dict[int, float] = field(default_factory=dict)  # latest start (offset) each job was promised


def _shape(r: Req) -> tuple:
    return (r.n_gpus, r.slots, r.exclusive, r.shared, r.vram, r.ram, r.only)


def reorder(
    queued: list[tuple[Req, float | None]],
    running: list[tuple[Req, list[int], float | None]],
    machine: Machine,
    guard: bool = True,
    *,
    slack: float = 3600.0,
    pinned: set[int] | frozenset[int] = frozenset(),
    limits: dict[int, float] | None = None,
    after: dict[int, set[int]] | None = None,
    per_gpu: PerGpu | None = None,
) -> Reorder:
    """Run jobs ahead of their turn when that makes everyone wait less overall.

    Candidates: a job (with an estimate) that could start right now but the
    queue order holds back, moved to the front together with the next 0, 1, 2,
    ... jobs of the same size behind it (so a batch of short whole-machine
    jobs can go before one long job). The candidate with the least total
    waiting wins, provided no job starts later than its queue-order start plus
    max(slack, half its own run time) (``pinned`` jobs: not later at all), nor
    later than an earlier promise in ``limits`` (offsets from now). Repeated
    reorders therefore cannot push a job back again and again. Jobs still
    waiting for others (``after``) are never moved."""
    after = after or {}
    base = simulate(queued, running, machine, guard, after=after, per_gpu=per_gpu)
    ids = [r.id for r, _ in queued]
    best = Reorder(ids, base)
    if slack <= 0 or len(queued) < 2:
        return best
    limits = limits or {}
    known = [i for i in ids if base[i] is not None]
    dur = {r.id: d for r, d in queued}

    def limit(i: int) -> float:
        b = base[i]
        allow = 0.0 if i in pinned else max(slack, 0.5 * (dur[i] or 0.0))
        return max(b, min(b + allow, limits.get(i, math.inf)))

    lim = {i: limit(i) for i in known}
    total_base = sum(base[i] for i in known)

    now = Usage(machine)
    for r, g, _ in running:
        now.add(r, g)
    # A job never passes an earlier job of the same size: equal jobs keep
    # their order (a session's runs stay in the order it submitted them).
    seen: set[tuple] = {_shape(queued[0][0])}
    for k in range(1, min(len(queued), REORDER_WINDOW)):
        req, d = queued[k]
        if _shape(req) in seen:
            continue
        seen.add(_shape(req))
        if d is None or base[req.id] == 0.0 or req.id in after or now.fit(req) is None:
            continue
        group = [
            j
            for j in range(k, len(queued))
            if _shape(queued[j][0]) == _shape(req) and dur[queued[j][0].id] is not None and queued[j][0].id not in after
        ]
        for n in range(1, len(group) + 1):
            front = set(group[:n])
            cand = [queued[j] for j in group[:n]] + [q for j, q in enumerate(queued) if j not in front]
            est = simulate(cand, running, machine, guard, after=after, per_gpu=per_gpu)
            if any(est[i] is None or est[i] > lim[i] + 1e-6 for i in known):
                break  # moving more of them only pushes the others back further
            gain = total_base - sum(est[i] for i in known)
            if gain >= REORDER_MIN_GAIN and gain > best.gain:
                moved = [queued[j][0].id for j in group[:n]]
                best = Reorder([r.id for r, _ in cand], est, moved, ids[:k], gain, lim)
    return best
