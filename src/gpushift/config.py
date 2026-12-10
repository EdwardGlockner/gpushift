"""Configuration: ~/.config/gpushift/config.toml, with defaults that scale to the
machine (number of GPUs, CPU-only)."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass, field

from . import gpus as gpus_mod
from . import paths

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


class ConfigError(ValueError):
    pass


@dataclass
class HookConfig:
    enabled: bool = True
    allow: list[str] = field(default_factory=list)  # extra regexes that are never blocked
    deny: list[str] = field(default_factory=list)  # extra regexes that are always blocked


@dataclass
class Config:
    gpus: list[int]  # GPU indices gpushift may use
    slots: int  # total slots (concurrency budget)
    shared_gpu: int | None  # GPU that --light jobs share
    gpu_free_perc: int = 75  # an unclaimed GPU counts as free if this % of its memory is free
    starvation_guard: bool = True
    fair_share: bool = False  # sessions take turns instead of first come, first served
    packing: bool = True  # jobs with a known GPU memory need may share a GPU
    ram_aware: bool = True  # jobs only start if their expected peak RAM fits
    ram_reserve_perc: int = 10  # % of RAM jobs never book, kept free as headroom
    ram_low_perc: int = 5  # with less than this % of RAM left, a job using more than booked is requeued; 0 = never
    cpu_low_priority: bool = True  # jobs run below normal priority, so other programs get the CPU first
    cpu_reserve: int = field(default_factory=lambda: default_cpu_reserve())  # logical CPUs jobs never use
    reorder_slack: int = 3600  # seconds a job may be passed to cut total waiting; 0 = off
    free_mode_default: str = "full"  # full | soft
    evict_timeout: int = 300  # seconds a resumable job gets to checkpoint before it is frozen
    notify_desktop: str = "failures"  # all | failures | off
    ui_port: int = 8237  # web dashboard on 127.0.0.1; 0 turns it off
    hook: HookConfig = field(default_factory=HookConfig)
    default_node: str = "local"  # where jobs run without --node: local, any, or a machine's name
    agents_may_use_nodes: bool = False  # Claude sessions may submit with --node
    detected: list[gpus_mod.GPU] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("detected")
        return d


def default_slots(n_gpus: int) -> int:
    if n_gpus:
        return 3 * n_gpus
    return max(1, (os.cpu_count() or 2) // 2)


def default_cpu_reserve() -> int:
    """A sixth of the logical CPUs (2 of 12), none on machines with under 4."""
    n = os.cpu_count() or 1
    return max(1, n // 6) if n >= 4 else 0


def read_raw() -> dict:
    f = paths.config_file()
    if not f.exists():
        return {}
    try:
        with open(f, "rb") as fh:
            return tomllib.load(fh)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{f}: {e}") from e


def load(detected: list[gpus_mod.GPU] | None = None) -> Config:
    raw = read_raw()
    if detected is None:
        # The daemon's latest reading when there is one: running nvidia-smi
        # takes ~0.1 s, too slow for every status call and dashboard refresh.
        from .control import gpu_readings

        detected = gpu_readings()
    all_idx = [g.index for g in detected]

    vis = raw.get("gpus")
    if vis is None:
        vis = all_idx
    if not isinstance(vis, list) or not all(isinstance(i, int) for i in vis):
        raise ConfigError("gpus must be a list of GPU indices, e.g. gpus = [0, 1]")
    if detected:
        missing = [i for i in vis if i not in all_idx]
        if missing:
            raise ConfigError(f"gpus lists {missing}, but only {all_idx} were detected")

    slots = raw.get("slots", default_slots(len(vis)))
    if not isinstance(slots, int) or slots < 1:
        raise ConfigError("slots must be an integer >= 1")

    shared = raw.get("shared_gpu", vis[-1] if vis else None)
    if shared is not None and shared not in vis:
        raise ConfigError(f"shared_gpu = {shared} is not one of the usable GPUs {vis}")

    perc = raw.get("gpu_free_perc", 75)
    if not isinstance(perc, int) or not 0 <= perc <= 100:
        raise ConfigError("gpu_free_perc must be an integer between 0 and 100")

    mode = raw.get("free_mode_default", "full")
    if mode not in ("full", "soft"):
        raise ConfigError('free_mode_default must be "full" or "soft"')

    evict_timeout = raw.get("evict_timeout", 300)
    if not isinstance(evict_timeout, int) or evict_timeout < 1:
        raise ConfigError("evict_timeout must be a positive number of seconds")

    reserve = raw.get("ram_reserve_perc", 10)
    if not isinstance(reserve, int) or not 0 <= reserve <= 90:
        raise ConfigError("ram_reserve_perc must be an integer between 0 and 90")

    ram_low = raw.get("ram_low_perc", 5)
    if not isinstance(ram_low, int) or not 0 <= ram_low <= 50:
        raise ConfigError("ram_low_perc must be an integer between 0 and 50 (0: never stop a job for RAM)")

    n_cpus = os.cpu_count() or 1
    cpu_reserve = raw.get("cpu_reserve", default_cpu_reserve())
    if not isinstance(cpu_reserve, int) or not 0 <= cpu_reserve < n_cpus:
        raise ConfigError(
            f"cpu_reserve must be an integer between 0 and {n_cpus - 1} (this machine has {n_cpus} logical CPUs)"
        )

    reorder_slack = raw.get("reorder_slack", 3600)
    if not isinstance(reorder_slack, int) or reorder_slack < 0:
        raise ConfigError("reorder_slack must be a whole number of seconds >= 0 (0 turns reordering off)")

    h = raw.get("hook", {}) or {}
    hook = HookConfig(
        enabled=bool(h.get("enabled", True)),
        allow=list(h.get("allow", [])),
        deny=list(h.get("deny", [])),
    )

    notify_desktop = (raw.get("notify", {}) or {}).get("desktop", "failures")
    if notify_desktop not in ("all", "failures", "off"):
        raise ConfigError('[notify] desktop must be "all", "failures" or "off"')

    ui_port = raw.get("ui_port", 8237)
    if not isinstance(ui_port, int) or not 0 <= ui_port <= 65535:
        raise ConfigError("ui_port must be a port number (0 turns the dashboard off)")

    n = raw.get("nodes", {}) or {}
    default_node = n.get("default", "local")
    if not isinstance(default_node, str) or not default_node.strip():
        raise ConfigError('[nodes] default must be "local", "any" or the name of a machine')

    return Config(
        default_node=default_node.strip(),
        agents_may_use_nodes=bool(n.get("agents", False)),
        gpus=list(vis),
        slots=slots,
        shared_gpu=shared,
        gpu_free_perc=perc,
        starvation_guard=bool(raw.get("starvation_guard", True)),
        fair_share=bool(raw.get("fair_share", False)),
        packing=bool(raw.get("packing", True)),
        ram_aware=bool(raw.get("ram_aware", True)),
        ram_reserve_perc=reserve,
        ram_low_perc=ram_low,
        cpu_low_priority=bool(raw.get("cpu_low_priority", True)),
        cpu_reserve=cpu_reserve,
        reorder_slack=reorder_slack,
        free_mode_default=mode,
        evict_timeout=evict_timeout,
        notify_desktop=notify_desktop,
        ui_port=ui_port,
        hook=hook,
        detected=[g for g in detected if g.index in vis],
    )


def template(detected: list[gpus_mod.GPU]) -> str:
    idx = [g.index for g in detected]
    gpu_lines = (
        "\n".join(f"#   GPU {g.index}: {g.name} ({g.mem_total / 1024:.1f} GB)" for g in detected)
        or "#   (none: CPU-only mode)"
    )
    shared = idx[-1] if idx else None
    return f"""\
# gpushift configuration. Every setting is optional; the commented values are the
# defaults gpushift computed for this machine. Uncomment a line to override it.
#
# Detected GPUs:
{gpu_lines}

# GPU indices gpushift may schedule on (like CUDA_VISIBLE_DEVICES).
# gpus = {idx}

# Total slots: the machine's concurrency budget. --light/--cpu use 1,
# --one/--two use 2, --exclusive uses all. Default: 3 per GPU. RAM is checked
# separately (ram_aware), so slots only need to cap how many jobs share the CPU.
# slots = {default_slots(len(idx))}

# GPU that --light jobs share. Default: the last GPU.
# shared_gpu = {shared if shared is not None else '"none"'}

# An unclaimed GPU only counts as free if this % of its memory is free. Keep it
# below 100 minus what your desktop/display uses on that GPU.
# gpu_free_perc = 75

# true: a waiting multi-GPU/exclusive job holds back everything behind it,
# so big jobs cannot starve; jobs behind it may only use idle GPUs if their
# estimate says they finish before it could start. false: any job that fits
# may jump ahead.
# starvation_guard = true

# What `gpushift free` does by default: "full" (evict resumable jobs, freeze the
# rest) or "soft" (freeze everything, VRAM stays allocated).
# free_mode_default = "full"

# Seconds a resumable job gets to save a checkpoint and exit during `gpushift free`
# before it is frozen instead.
# evict_timeout = 300

# false: first come, first served. true: Claude sessions (and you) take turns,
# so one session's long list of jobs can't hold everyone else up.
# fair_share = false

# true: a job whose GPU memory need is known (--vram, or learned from earlier
# runs of the same command) may share a GPU with other such jobs if they fit.
# packing = true

# true: a job only starts if the RAM it is expected to need at its peak (--ram,
# or learned from earlier runs of the same command; 2 GB if unknown) fits
# beside what running jobs have booked and what other programs use.
# ram_aware = true

# % of RAM that jobs never book, kept free for the desktop and surprises.
# ram_reserve_perc = 10

# When less than this % of RAM is left and a running job uses more RAM than it
# was booked for, the newest such job that is resumable or --restartable is
# stopped and put back at the front of the queue, booked at what it really
# used. Other jobs are never stopped. 0: never stop a job for RAM.
# ram_low_perc = 5

# true: jobs run below normal CPU priority, so the desktop and other programs
# get the CPU first. Jobs still use all the CPU time nobody else wants.
# cpu_low_priority = true

# Logical CPUs that jobs never use, kept free so the machine stays responsive.
# Default: a sixth of them. 0: jobs may use every CPU.
# cpu_reserve = {default_cpu_reserve()}

# A job may run ahead of its turn when that cuts the total waiting, e.g. a
# short whole-machine job before a long one-GPU job. No job is pushed back by
# more than this many seconds or half its own run time, whichever is larger;
# jobs moved up with --priority are never pushed back. 0 turns this off.
# reorder_slack = 3600

# Port of the web dashboard (`gpushift ui`), on 127.0.0.1 only. 0 turns it off.
# ui_port = 8237

[notify]
# Desktop notifications when jobs end: "all", "failures" or "off".
# desktop = "failures"

[nodes]
# Other machines that run jobs for this one (`gpushift serve`, `gpushift join`).
# Where a job runs when it is submitted without --node: "local" (here), "any"
# (here or on a machine that joined, whichever is free first) or a machine's name.
# default = "local"
# true: Claude sessions may send jobs to other machines with --node.
# agents = false

[hook]
# The Claude Code hook that redirects direct GPU launches to `gpushift submit`.
# enabled = true
# Regexes for commands that must never be blocked / always be blocked.
# allow = ['^python scripts/quick_check\\.py']
# deny = ['my_trainer']
"""
