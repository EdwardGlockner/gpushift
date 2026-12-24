"""gpushift command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from . import __version__, autostart, config, control, daemon, db, gpus, nodes, notify, paths, scheduler
from ._proc import NO_WINDOW
from .scheduler import PRESETS, PresetError, preset_requirements


class CLIError(Exception):
    pass


# ---------------------------------------------------------------- formatting


def parse_duration(s: str) -> int:
    """'40m', '1h30m', '90s', '2h', '1.5h'; a bare number means minutes."""
    s = s.strip().lower()
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return int(float(s) * 60)
    total = 0.0
    pos = 0
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*([dhms])", s):
        if m.start() != pos and s[pos : m.start()].strip():
            raise CLIError(f"cannot parse duration {s!r} (examples: 40m, 1h30m, 90s)")
        total += float(m.group(1)) * {"d": 86400, "h": 3600, "m": 60, "s": 1}[m.group(2)]
        pos = m.end()
    if pos == 0 or s[pos:].strip():
        raise CLIError(f"cannot parse duration {s!r} (examples: 40m, 1h30m, 90s)")
    return int(total)


def parse_gpu_pin(spec: str, cfg, preset: str, n_gpus: int) -> list[int]:
    """--gpu 0, --gpu 1070, --gpu 0,1: the GPUs a job may run on, by index or
    by part of the GPU's name (every GPU whose name matches)."""
    if preset in ("cpu", "exclusive"):
        raise CLIError(f"--gpu cannot be combined with --{preset}")
    names = {g.index: g.name for g in cfg.detected}
    out: list[int] = []
    for part in (x.strip() for x in spec.split(",")):
        if not part:
            continue
        # A number is a GPU index if there is such a GPU, else part of a name (1070).
        if part.isdigit() and int(part) in cfg.gpus:
            hit = [int(part)]
        else:
            hit = [i for i in cfg.gpus if part.lower() in names.get(i, "").lower()]
            if not hit:
                have = ", ".join(f"{i} ({names.get(i, '?')})" for i in cfg.gpus) or "none"
                raise CLIError(f"--gpu {part}: no such GPU number, and no GPU's name contains {part!r}; GPUs: {have}")
        out += [i for i in hit if i not in out]
    if not out:
        raise CLIError("--gpu takes GPU numbers or part of a GPU's name, e.g. --gpu 0 or --gpu 1070")
    if n_gpus > len(out):
        raise CLIError(f"the job needs {n_gpus} GPUs but --gpu allows only {len(out)} (GPU {', '.join(map(str, out))})")
    return sorted(out)


def preset_col(j: dict) -> str:
    """'one', or 'one@0' for a job pinned to GPU 0 (--gpu)."""
    only = j.get("only_gpus") or []
    return j["preset"] + ("@" + ",".join(map(str, only)) if only else "")


def short_gpu_name(name: str) -> str:
    """'NVIDIA GeForce GTX 1070' -> 'GTX 1070'."""
    return re.sub(r"^(NVIDIA|AMD)\s+(GeForce\s+|Radeon\s+)?", "", name or "").strip()


def gpu_label(gpus: list[int] | None, cfg=None) -> str:
    """'GPU 0 (GTX 1070)' for a pinned job, '' when it may use any GPU."""
    if not gpus:
        return ""
    names = {g.index: short_gpu_name(g.name) for g in (cfg.detected if cfg else [])}
    return "GPU " + ", ".join(f"{i} ({names[i]})" if names.get(i) else str(i) for i in gpus)


def parse_size(s: str) -> int:
    """'6G', '6GB', '500M', '1.5g'; a bare number means GB. Returns MiB."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([gm]i?b?)?\s*", s.lower())
    if not m:
        raise CLIError(f"cannot parse memory size {s!r} (examples: 6G, 500M)")
    n = float(m.group(1))
    return int(n if (m.group(2) or "g").startswith("m") else n * 1024)


def fmt_dur(sec: float | None) -> str:
    if sec is None:
        return "?"
    sec = int(max(sec, 0))
    if sec < 60:
        return f"{sec}s"
    m, _ = divmod(sec, 60)
    h, m = divmod(m, 60)
    d, h = divmod(h, 24)
    if d:
        return f"{d}d{h:02d}h"
    if h:
        return f"{h}h{m:02d}m"
    return f"{m}m"


def fmt_clock(ts: float | None) -> str:
    if ts is None:
        return "?"
    lt = time.localtime(ts)
    if time.strftime("%Y%m%d", lt) == time.strftime("%Y%m%d"):
        return time.strftime("%H:%M", lt)
    return time.strftime("%a %H:%M", lt)


def fmt_start(ts: float | None, mode: str, span: tuple[float, float] | None = None) -> str:
    """ "~1h20m (14:52)", or with a span of possible starts "~1h20m (14:40-15:20)"."""
    if mode != "normal":
        return "paused"
    if ts is None:
        return "unknown"
    rel = ts - time.time()
    if rel < 30 and not (span and span[1] - time.time() >= 30):
        return "now"
    if span and fmt_clock(span[0]) != fmt_clock(span[1]):
        lo = "now" if span[0] - time.time() < 30 else fmt_clock(span[0])
        return f"~{fmt_dur(rel)} ({lo}-{fmt_clock(span[1])})"
    return f"~{fmt_dur(rel)} ({fmt_clock(ts)})"


def iso(ts: float | None) -> str | None:
    return None if ts is None else time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(ts))


def trunc(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 3] + "..."


def duration_fields(con, j: dict) -> dict:
    span = control.duration_span(con, j, control.placed_gpus(j), control.gpu_speeds(con))
    lo, mid, hi = span or (None, None, None)
    return {
        "expected_duration_s": None if mid is None else round(mid),
        # middle half of what earlier runs took; None when that says nothing useful
        "expected_duration_range_s": [round(lo), round(hi)] if span and hi - lo >= 60 else None,
    }


def stall_public(con, j: dict) -> str | None:
    """Why a running job looks stuck, right now (see control.stall); None if it doesn't."""
    if j["state"] != "running":
        return None
    info = control.stall(con, j, None, control.gpu_speeds(con))
    if info is None:
        return None
    cores = (db.get_kv(con, "job_cpu", {}) or {}).get(str(j["id"]))
    return notify.stall_text(info, cores)


def job_public(con, j: dict) -> dict:
    runtime = control.ran(j)
    return {
        "id": j["id"],
        "state": j["state"],
        "preset": j["preset"],
        "n_gpus": j["n_gpus"],
        "slots": j["slots"],
        "gpus": j["gpus"] or [],
        "tag": j["tag"],
        "project": j["project"],
        "session": j["session"],
        "command": j["command"],
        "cwd": j["cwd"],
        "submitted_at": iso(j["submitted_at"]),
        "started_at": iso(j["started_at"]),
        "ended_at": iso(j["ended_at"]),
        "frozen_at": iso(j["frozen_at"]),
        "runtime_s": round(runtime),
        "exit_code": j["exit_code"],
        "eta_s": j["eta_seconds"],
        **duration_fields(con, j),
        "resumable": control.is_resumable(j),
        "restartable": bool(j["restartable"]),
        "vram_mb": j["vram_mb"],
        "peak_vram_mb": j["peak_vram_mb"],
        "ram_mb": j.get("ram_mb"),
        "peak_ram_mb": j.get("peak_ram_mb"),
        "evictions": j["evictions"],
        "resume": bool(j["resume"]),
        "after": j.get("after_ids") or [],
        "only_gpus": j.get("only_gpus") or [],  # --gpu: the GPUs it may run on; [] = any
        "stall": stall_public(con, j),  # why it looks stuck, or None
        "ram_note": j.get("ram_note"),  # the daemon's last warning about its RAM, or None
        "log": str(paths.log_file(j["id"])),
        "note": j["note"],
        "node": j.get("node"),  # --node: the machine it may run on ("any", a name); None = this one
        "on_node": j.get("on_node"),  # the machine it was handed to, if any
    }


def node_public(n: dict, now: float | None = None) -> dict:
    """A machine that joined this one, as `gpushift nodes --json` and the dashboard show it."""
    now = time.time() if now is None else now
    info = n["info"]
    cap = info.get("capacity") or {}
    return {
        "name": n["name"],
        "online": now - n["seen_at"] < nodes.OFFLINE_AFTER,
        "seen_at": iso(n["seen_at"]),
        "seen_ago_s": round(now - n["seen_at"], 1),
        "mode": cap.get("mode"),  # "normal", or "free"/"soft" while its owner has freed it
        "os": info.get("os"),
        "version": info.get("version"),
        "gpus": info.get("gpus") or [],
        "idle_gpus": cap.get("idle_gpus"),
        "slots": info.get("slots"),
    }


def node_state(n: dict) -> str:
    if not n["online"]:
        return f"offline (last seen {fmt_dur(n['seen_ago_s'])} ago)"
    if n["mode"] not in (None, "normal"):
        return "paused (freed by its owner)"
    return "online"


def resolve_node(con, cfg, asked: str | None) -> str | None:
    """--node (or the configured default) -> None for this machine, "any", or a known machine's name."""
    node = (asked or cfg.default_node).strip()
    if node.lower() == nodes.LOCAL:
        return None
    if asked and os.environ.get("CLAUDE_CODE_SESSION_ID") and not cfg.agents_may_use_nodes:
        raise CLIError(
            "--node is the user's to choose: jobs run on this machine unless the user sends them elsewhere "
            "(or sets [nodes] agents = true in the config). Submit without --node."
        )
    known = [n["name"] for n in db.nodes(con)]
    if node.lower() == nodes.ANY:
        if not known:
            raise CLIError(
                "--node any: no machine has joined this one yet (`gpushift serve`, then `gpushift join` there)"
            )
        return nodes.ANY
    if node not in known:
        have = ", ".join(known) if known else "none yet; run `gpushift serve`, then `gpushift join` on that machine"
        raise CLIError(f"--node {node}: no such machine (joined: {have})")
    return node


# ---------------------------------------------------------------- context


def load_cfg() -> config.Config:
    try:
        return config.load()
    except config.ConfigError as e:
        raise CLIError(f"invalid config: {e}") from e


def project_name(cwd: str) -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=NO_WINDOW,
        )
        if r.returncode == 0 and r.stdout.strip():
            return Path(r.stdout.strip()).name
    except (OSError, subprocess.TimeoutExpired):
        pass
    return Path(cwd).name or cwd


def git_bash() -> str | None:
    """On Windows, the bash.exe of the Git Bash (MSYS2) session gpushift was called
    from, or None. Never WSL's bash in System32, which is a different system."""
    if os.name != "nt" or not os.environ.get("MSYSTEM"):
        return None
    exe = shutil.which("bash")
    if not exe or Path(exe).parent.name.lower() in ("system32", "windowsapps"):
        return None
    return exe


def windows_style(command: str) -> bool:
    """A shell string written for cmd.exe: it has backslash paths such as
    `.venv\\Scripts\\python.exe`, which bash would read as escapes."""
    return bool(re.search(r"[\w.]\\[\w.]", command))


def check_program_name(cmd: list[str]) -> None:
    """Catch a command that was half-quoted, e.g. `"python run.py a 1" --flag`:
    the quoted part would be taken as the name of one program."""
    prog = cmd[0]
    if len(cmd) < 2 or not re.search(r"\s", prog) or os.path.exists(prog) or shutil.which(prog):
        return
    raise CLIError(
        f"the program to run is {prog!r}, which contains spaces, so gpushift would look for a program with that whole "
        "name. Pass the command as separate words (gpushift submit -- python run.py a 1 --flag) or quote all of it "
        'as one string (gpushift submit -- "python run.py a 1 --flag").'
    )


def check_runnable(cmd: list[str], cwd: str) -> None:
    """Fail at submit time, not hours later, when the program or the Python
    script does not exist."""
    prog = cmd[0]
    if not (os.path.exists(os.path.join(cwd, prog)) or shutil.which(prog)):
        raise CLIError(f"program not found: {prog!r} (not on PATH and not a file in {cwd})")
    if not re.fullmatch(r"(python(\d+(\.\d+)?)?|py|pythonw)(\.exe)?", Path(prog).name, re.I):
        return
    args = iter(cmd[1:])
    for a in args:
        if a in ("-m", "-c", "-"):
            return
        if a in ("-W", "-X"):  # options that take a value
            next(args, None)
            continue
        if a.startswith("-"):
            continue
        if a.endswith(".py") and not os.path.exists(os.path.join(cwd, a)):
            raise CLIError(f"script not found: {a!r} (relative to {cwd})")
        return


def submit_hints(con, j: dict) -> list[str]:
    """What looks wrong in a job just submitted, judged by earlier successful
    runs of the same command: a --ram or --eta far from what they measured,
    or a 1-GPU job that will hold a whole GPU for want of --vram."""
    rows = con.execute(
        "SELECT peak_ram_mb, total_runtime FROM jobs WHERE state='done' AND command=? AND project IS ? "
        "ORDER BY ended_at DESC LIMIT 5",
        (j["command"], j["project"]),
    ).fetchall()
    hints = []
    peaks = [r["peak_ram_mb"] for r in rows if r["peak_ram_mb"]]
    if j["ram_mb"] and peaks:
        peak, gb = max(peaks), lambda mb: f"{mb / 1024:.1f} GB"
        if j["ram_mb"] > max(2 * peak, peak + 1024):
            hints.append(
                f"--ram {gb(j['ram_mb'])} is {j['ram_mb'] / peak:.0f}x the {gb(peak)} earlier runs of this command "
                "peaked at, and it keeps other jobs waiting for RAM. Leave --ram out: gpushift books that peak "
                "plus a margin."
            )
        elif j["ram_mb"] < peak:
            hints.append(
                f"--ram {gb(j['ram_mb'])} is less than the {gb(peak)} earlier runs of this command peaked at. "
                "Leave --ram out: gpushift books that peak plus a margin."
            )
    runs = [r["total_runtime"] for r in rows if r["total_runtime"] and r["total_runtime"] > 0]
    if j["eta_seconds"] and runs:
        took = statistics.median(runs)
        if j["eta_seconds"] > 3 * took or j["eta_seconds"] < took / 3:
            hints.append(
                f"--eta {fmt_dur(j['eta_seconds'])}, but earlier runs of this command took about {fmt_dur(took)}."
            )
    if j["preset"] == "one" and j["n_gpus"] == 1 and control.vram_need(con, j) is None:
        hints.append(
            "it holds a whole GPU until it ends. If you know its GPU memory need (e.g. a measured peak plus a "
            "fifth), pass --vram so it can share a GPU and start sooner."
        )
    return hints


def ensure_daemon(quiet: bool = False) -> bool:
    if daemon.is_running():
        return True
    ok = daemon.start_background()
    if not quiet:
        print(
            "started the gpushift daemon"
            if ok
            else "warning: could not start the gpushift daemon; run `gpushift doctor`",
            file=sys.stderr,
        )
    return ok


def get_job_or_fail(con, job_id: int) -> dict:
    j = db.get_job(con, job_id)
    if j is None:
        raise CLIError(f"job {job_id} not found")
    return j


def _print_json(obj) -> None:
    print(json.dumps(obj, indent=2))


# ---------------------------------------------------------------- commands


def cmd_submit(a) -> int:
    cmd = list(a.cmd or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise CLIError("nothing to run. Usage: gpushift submit --one -- python train.py")
    cfg = load_cfg()
    con = db.connect()
    node = resolve_node(con, cfg, a.node)
    there = node not in (None, nodes.ANY)  # it runs on one named machine, never here
    if node and a.gpu:
        raise CLIError("--gpu names a GPU of this machine; it cannot be combined with --node")
    n_gpus, total_slots = len(cfg.gpus), cfg.slots
    if there:  # what that machine has decides what fits
        info = next(n["info"] for n in db.nodes(con) if n["name"] == node)
        n_gpus, total_slots = len(info.get("gpus") or []), info.get("slots") or 1
    preset = a.preset or ("one" if n_gpus else "cpu")
    try:
        req = preset_requirements(preset, n_gpus, total_slots, gpus=a.gpus, slots=a.slots)
    except PresetError as e:
        if node == nodes.ANY:
            raise CLIError(f"{e}. --node any needs a job this machine could run too; name the machine instead") from e
        raise CLIError(f"{node}: {e}" if there else str(e)) from e
    if preset == "light" and not there and cfg.shared_gpu is None:
        raise CLIError("--light needs a shared GPU, but none is configured")
    only = parse_gpu_pin(a.gpu, cfg, preset, req["n_gpus"]) if a.gpu else None
    ram_mb = parse_size(a.ram) if a.ram else None
    # A job that asks for more RAM than jobs can ever book would wait for good.
    most = info.get("ram_max_mb") if there else control.ram_ceiling(cfg)
    if ram_mb and most is not None and ram_mb > most:
        where = node if there else "this machine"
        hint = "" if there else f" (its RAM minus ram_reserve_perc = {cfg.ram_reserve_perc})"
        any_ = (
            ". --node any needs a job this machine could run too; name the machine instead" if node == nodes.ANY else ""
        )
        raise CLIError(
            f"--ram {a.ram}: {where} has only {most / 1024:.1f} GB RAM for jobs{hint}, so this job could never start{any_}"
        )

    cwd = os.getcwd()
    check_program_name(cmd)
    shell = len(cmd) == 1 and bool(re.search(r"[\s&|<>;]", cmd[0]))
    if not shell and not there:  # on another machine the program may be somewhere else
        check_runnable(cmd, cwd)
    command = cmd[0] if len(cmd) == 1 else (subprocess.list2cmdline(cmd) if os.name == "nt" else shlex.join(cmd))
    if shell and not windows_style(cmd[0]) and (bash := git_bash()):
        # Written for the Git Bash it was submitted from (/c/... paths, cp,
        # 2>&1); cmd.exe would misread it, so run it in that bash.
        cmd, shell = [bash, "-c", cmd[0]], False
    project = project_name(cwd)
    after = parse_after(con, a.after)
    with db.tx(con):
        pos = db.front_position(con) if a.priority else db.back_position(con)
        jid = db.insert_job(
            con,
            state="queued",
            prio=int(a.priority),
            preset=preset,
            n_gpus=req["n_gpus"],
            slots=req["slots"],
            exclusive=int(req["exclusive"]),
            shared=int(req["shared"]),
            position=pos,
            argv=cmd,
            command=command,
            shell=int(shell),
            cwd=cwd,
            env=control.filtered_env(),
            tag=a.tag or project,
            project=project,
            session=os.environ.get("CLAUDE_CODE_SESSION_ID"),
            eta_seconds=parse_duration(a.eta) if a.eta else None,
            resumable=int(a.resumable),
            restartable=int(a.restartable),
            vram_mb=parse_size(a.vram) if a.vram else None,
            ram_mb=ram_mb,
            after_ids=after or None,
            only_gpus=only,
            node=node,
        )
    paths.job_dir(jid).mkdir(parents=True, exist_ok=True)
    if not a.no_start:
        ensure_daemon(quiet=a.json)
    if there:
        return _submitted_elsewhere(con, a, jid, preset, node)

    spans: dict = {}
    queue, starts = control.queue_and_starts(con, cfg, spans_out=spans)
    position = next((i + 1 for i, q in enumerate(queue) if q["id"] == jid), None)
    est = starts.get(jid)
    mode = db.get_mode(con)
    hints = submit_hints(con, db.get_job(con, jid))
    if a.json:
        _print_json(
            {
                "id": jid,
                "preset": preset,
                "position": position,
                "est_start": iso(est),
                "est_start_range": [iso(t) for t in spans[jid]] if jid in spans else None,
                "mode": mode,
                "node": node,
                "log": str(paths.log_file(jid)),
                "hints": hints,
            }
        )
        return 0
    desc = {
        "light": "shared GPU",
        "one": "1 GPU",
        "two": f"{req['n_gpus']} GPUs",
        "exclusive": "whole machine",
        "cpu": "CPU only",
    }[preset]
    if only:
        desc += f", only on {gpu_label(only, cfg)}"
    print(
        f"job {jid} queued ({preset}: {desc}, {req['slots']} slot{'s' if req['slots'] != 1 else ''}) tag={a.tag or project}"
    )
    waits = next((q["waiting_for"] for q in queue if q["id"] == jid), [])
    if waits:
        print(f"position {position} of {len(queue)}; starts after job {', '.join(map(str, waits))} has finished")
    else:
        print(f"position {position} of {len(queue)}, estimated start: {fmt_start(est, mode, spans.get(jid))}")
    if node == nodes.ANY:
        print("it may also run on another machine (--node any), whichever is free first")
    if mode != "normal":
        print("note: the queue is paused (free mode); it will start after `gpushift resume`")
    for h in hints:
        print(f"check: {h}")
    if hints:
        print(f"to fix it, cancel it (gpushift cancel {jid}) and submit it again")
    print(f"logs: gpushift logs {jid} -f")
    if os.environ.get("CLAUDE_CODE_SESSION_ID"):
        print("to be woken when it ends, run `gpushift wait` as a background command (one is enough for all your jobs)")
    return 0


def _submitted_elsewhere(con, a, jid: int, preset: str, node: str) -> int:
    """What `submit --node <machine>` prints."""
    n = node_public(next(n for n in db.nodes(con) if n["name"] == node))
    if a.json:
        _print_json({"id": jid, "preset": preset, "node": node, "node_online": n["online"], "log": str(paths.log_file(jid))})  # fmt: skip
        return 0
    print(f"job {jid} queued for {node} ({preset}) tag={db.get_job(con, jid)['tag']}")
    if node_state(n) == "online":
        print(
            f"it starts when {node} has room for it, in the same folder there; this machine's environment is not sent"
        )
    else:
        print(f"note: {node} is {node_state(n)}; the job waits until it takes jobs again")
    print(f"logs: gpushift logs {jid} -f")
    if os.environ.get("CLAUDE_CODE_SESSION_ID"):
        print("to be woken when it ends, run `gpushift wait` as a background command (one is enough for all your jobs)")
    return 0


def parse_after(con, values: list[str] | None) -> list[int]:
    """--after 12 --after 13,14 -> [12, 13, 14], checking that each job exists
    and can still finish successfully."""
    ids: list[int] = []
    for v in values or []:
        for part in v.replace(" ", "").split(","):
            if not part:
                continue
            if not part.isdigit():
                raise CLIError(f"--after takes job ids, e.g. --after 12 or --after 12,13 (got {part!r})")
            ids.append(int(part))
    for i in dict.fromkeys(ids):
        j = db.get_job(con, i)
        if j is None:
            raise CLIError(f"--after {i}: there is no job {i}")
        if j["state"] in ("failed", "cancelled"):
            raise CLIError(f"--after {i}: job {i} {j['state']}, so this job would never run")
    return list(dict.fromkeys(ids))


def unplaced_reasons(queue: list[dict], placed: dict, machine) -> dict[int, str]:
    """Why each queued job the forecast can't place has no start time."""
    out: dict[int, str] = {}
    for j in queue:
        if j["id"] in placed:
            continue
        why = scheduler.never_fits(control.req_of(j), machine)
        if why:
            out[j["id"]] = why + (" (other programs use the rest)" if "in total" in why or "is free on" in why else "")
    for j in queue:
        if j["id"] in placed or j["id"] in out:
            continue
        stuck = [d for d in j.get("waiting_for") or [] if d in out]
        out[j["id"]] = (
            f"waits for job {', '.join(map(str, stuck))}, which can't start either"
            if stuck
            else "a job it waits for has no expected end (no estimate, or past it)"
        )
    return out


_RAM_SHORT = re.compile(r"needs ([\d.]+) GB RAM, but (.*)")


def never_lines(never: list[int], why: dict) -> list[str]:
    """One line per job that can't start, except that jobs held up by the same
    RAM shortage share a line instead of repeating it for each job."""
    lines: list[str] = []
    short: dict[str, list[tuple[int, float]]] = {}
    for jid in never:
        reason = why[str(jid)] if str(jid) in why else why[jid]
        m = _RAM_SHORT.fullmatch(reason)
        if m:
            short.setdefault(m[2], []).append((jid, float(m[1])))
        else:
            lines.append(f"job {jid} can't start: it {reason}.")
    for tail, group in short.items():
        if len(group) == 1:
            jid, gb = group[0]
            lines.append(f"job {jid} can't start: it needs {gb:.1f} GB RAM, but {tail}.")
            continue
        lo, hi = min(g for _, g in group), max(g for _, g in group)
        need = f"{lo:.1f} GB" if lo == hi else f"{lo:.1f}–{hi:.1f} GB"
        ids = ", ".join(str(j) for j in sorted(j for j, _ in group))
        lines.append(
            f"{len(group)} jobs can't start until other programs free RAM: they need {need} each, but {tail}. (Jobs {ids}.)"
        )
    return lines


def timeline(con, running: list[dict], queue: list[dict], placed: dict, machine=None) -> dict:
    """What runs on which GPU and when: running jobs (end = expected end or
    None) and the queued jobs the forecast can place. Times are unix seconds.
    ``why`` says, for each job that can't be placed, why not."""
    now = time.time()
    items = []
    speeds = control.gpu_speeds(con)
    for j in running:
        left = control.time_left(con, j, now, speeds)
        exp = control.expected_duration(con, j, control.placed_gpus(j), speeds)
        # overdue: past its estimate, so the end is only a guess (see time_left)
        items.append(
            {"id": j["id"], "gpus": j["gpus"] or [], "start": j["started_at"], "end": None if left is None else now + left,
             "state": j["state"], "overdue": exp is not None and control.ran(j, now) > exp}
        )  # fmt: skip
    for j in queue:
        if j["id"] in placed:
            start, gpus, end = placed[j["id"]]
            items.append({"id": j["id"], "gpus": gpus, "start": start, "end": end, "state": "queued"})
    unplaced = [j["id"] for j in queue if j["id"] not in placed]
    why = unplaced_reasons(queue, placed, machine) if machine is not None and unplaced else {}
    never = [j["id"] for j in queue if j["id"] in why and scheduler.never_fits(control.req_of(j), machine)]
    # why: job id -> why it can't be placed; never: jobs that can't start until other programs free memory
    return {
        "now": now,
        "items": items,
        "unplaced": unplaced,
        "why": {str(k): v for k, v in why.items()},
        "never": never,
    }


def status_data(con, cfg) -> dict:
    mode = db.get_mode(con)
    running = db.active(con)
    placed: dict = {}
    spans: dict = {}
    queue, est = control.queue_and_starts(con, cfg, placed, spans)
    live = {g.index: g for g in control.gpu_readings(con)}
    gpu_rows = []
    for i in cfg.gpus:
        g = live.get(i) or next((d for d in cfg.detected if d.index == i), None)
        gpu_rows.append(
            {
                "index": i,
                "name": g.name if g else None,
                "mem_total_mb": g.mem_total if g else None,
                "mem_used_mb": g.mem_used if g else None,
                "util_pct": g.util if g else None,
                "temp_c": g.temp if g else None,
                "power_w": g.power if g else None,
                "power_limit_w": g.power_limit if g else None,
                "fan_pct": g.fan if g else None,
                "clock_mhz": g.clock if g else None,
                "shared": i == cfg.shared_gpu,
                "jobs": [j["id"] for j in running if i in (j["gpus"] or [])],
            }
        )
    hb = db.get_kv(con, "daemon_heartbeat")
    q = []
    for n, j in enumerate(queue, 1):
        d = job_public(con, j)
        d["position"] = n
        d["turn"] = j.get("turn", n)  # place in queue order (est_start order can differ)
        d["waiting_for"] = j.get("waiting_for", [])
        d["est_start"] = iso(est.get(j["id"]))
        # earliest and latest start if jobs run as short/long as the middle half of earlier runs
        d["est_start_range"] = [iso(t) for t in spans[j["id"]]] if j["id"] in spans else None
        q.append(d)
    return {
        "schema": 1,
        "mode": mode,
        "mode_since": iso(db.get_kv(con, "mode_since")) if mode != "normal" else None,
        "daemon": {
            "running": daemon.is_running(),
            "pid": db.get_kv(con, "daemon_pid"),
            "heartbeat_age_s": None if hb is None else round(time.time() - hb, 1),
        },
        "slots": {"total": cfg.slots, "used": sum(j["slots"] for j in running)},
        "ram": ram_status(con, cfg, running),
        "gpus": gpu_rows,
        "running": [job_public(con, j) for j in running],
        # machines that joined this one, and unfinished jobs that are on one of them or wait for one
        "nodes": [node_public(n) for n in db.nodes(con)],
        "elsewhere": [job_public(con, j) for j in db.elsewhere(con)],
        # heavy work Claude sessions run without the queue (see outside.py)
        "outside": [{k: v for k, v in r.items() if k not in ("ctime", "told")} for r in db.get_kv(con, "outside", [])],
        "queue": q,
        "recent": [job_public(con, j) for j in db.recent(con, 5)],
        "cpu": control.cpu_reading(con),
        "timeline": timeline(con, running, queue, placed, control.live_machine(cfg, con)),
        "_est": est,
        "_spans": spans,
    }


def ram_status(con, cfg, running: list[dict]) -> dict | None:
    """RAM booked by running jobs against what jobs may book (None when the
    RAM check is off or the daemon has no recent reading)."""
    budget = control.daemon_ram(con) if cfg.ram_aware else None
    if budget is None:
        return None
    most = db.get_kv(con, "ram_max")
    return {
        "booked_mb": control.ram_booked_total(con, running, most),
        "budget_mb": budget,
        "in_use_mb": sum(control.job_ram(con).values()),
        "max_mb": most,  # the budget if no other program used any RAM: a job that needs more can never start
    }


def cmd_status(a) -> int:
    cfg = load_cfg()
    con = db.connect()
    s = status_data(con, cfg)
    est = s.pop("_est")
    est_spans = s.pop("_spans")
    why, never = s["timeline"]["why"], s["timeline"]["never"]
    if a.json:
        _print_json(s)
        return 0
    if a.md:
        print("\n".join(status_md(con, s, est, est_spans, why, never)))
        return 0
    mode = s["mode"]
    mode_txt = {
        "normal": "normal",
        "free": "FREE (queue paused, machine freed)",
        "soft": "FREE --soft (queue paused, jobs frozen)",
    }[mode]
    dm = "running" if s["daemon"]["running"] else "NOT RUNNING (`gpushift start`)"
    ram = s["ram"]
    ram_txt = (
        f"  |  RAM: jobs booked {ram['booked_mb'] / 1024:.1f} of {ram['budget_mb'] / 1024:.1f} GB allowed"
        if ram
        else ""
    )
    if ram and ram["booked_mb"] > ram["budget_mb"]:
        ram_txt += " (overbooked)"
    print(
        f"gpushift  mode: {mode_txt}  |  daemon: {dm}  |  slots: {s['slots']['used']}/{s['slots']['total']} used{ram_txt}"
    )
    print()
    by_id = {j["id"]: j for j in s["running"]}

    def job_line(j):
        st = "" if j["state"] == "running" else f" [{j['state'].upper()}]"
        exp = j["expected_duration_s"]
        if j["state"] == "running" and exp and j["runtime_s"] > exp:
            st = f" [over its {fmt_dur(exp)} estimate]"
        if j["stall"]:
            st = " [looks stuck, see below]"
        return f"job {j['id']:<4} {preset_col(j):<9} {trunc(j['tag'] or '', 14):<14} {fmt_dur(j['runtime_s']):>6}{st}  {trunc(j['command'], 50)}"

    for g in s["gpus"]:
        mem = f"{g['mem_used_mb'] / 1024:.1f}/{g['mem_total_mb'] / 1024:.1f} GB" if g["mem_total_mb"] else ""
        name = trunc((g["name"] or "").replace("NVIDIA ", "").replace("GeForce ", "").replace("AMD ", ""), 16)
        label = f"GPU {g['index']} {name:<16} {mem:<13}" + ("(shared) " if g["shared"] else "         ")
        if not g["jobs"]:
            print(f"{label}idle")
        for k, jid in enumerate(g["jobs"]):
            print(f"{label if k == 0 else ' ' * len(label)}{job_line(by_id[jid])}")
    cpu_jobs = [j for j in s["running"] if not j["gpus"]]
    label = f"{'CPU':<47}"
    if cpu_jobs or not s["gpus"]:
        if not cpu_jobs:
            print(f"{label}idle")
        for k, j in enumerate(cpu_jobs):
            print(f"{label if k == 0 else ' ' * len(label)}{job_line(j)}")
    for j in s["running"]:
        if j["stall"]:
            print(f"  job {j['id']} looks stuck: {j['stall']}. Check `gpushift logs {j['id']}`.")
    for r in s["outside"]:
        print(f"  outside the queue (session {r['session'][:4]}): {notify.outside_text(r)}.")
    print()
    if s["queue"]:
        print(f"Queue ({len(s['queue'])} waiting)")
        print(f"  {'pos':>3}  {'id':<4} {'preset':<9} {'tag':<14} {'waiting':>7}  {'est. start':<29} command")
        raw = {q["id"]: q for q in db.queued(con)}
        for j in s["queue"]:
            waited = time.time() - raw[j["id"]]["submitted_at"] if j["id"] in raw else None
            flag = " (resume)" if j["resume"] else ""
            start = fmt_start(est.get(j["id"]), mode, est_spans.get(j["id"]))
            if j["waiting_for"] and est.get(j["id"]) is None:
                start = "after job " + ",".join(map(str, j["waiting_for"]))
            if j["id"] in never:
                start = "can't start (see below)"
            print(
                f"  {j['position']:>3}  {j['id']:<4} {preset_col(j):<9} {trunc(j['tag'] or '', 14):<14} {fmt_dur(waited):>7}  "
                f"{trunc(start, 29):<29} {trunc(j['command'], 34)}{flag}"
            )
        for line in never_lines(never, why):
            print(f"  {line}")
    else:
        print("Queue empty")
    for line in elsewhere_lines(s):
        print(line)
    if s["recent"] and not a.short:
        print()
        print("Recent")
        raw = {r["id"]: r for r in db.recent(con, 5)}
        for j in s["recent"]:
            ended = raw[j["id"]]["ended_at"] if j["id"] in raw else None
            rc = "" if j["exit_code"] is None else f" (exit {j['exit_code']})"
            print(
                f"  job {j['id']:<4} {j['state']:<9}{rc:<9} {trunc(j['tag'] or '', 14):<14} ran {fmt_dur(j['runtime_s']):>6}, "
                f"ended {fmt_dur(time.time() - ended) if ended else '?'} ago  {trunc(j['command'], 36)}"
            )
    return 0


def _cell(text: str) -> str:
    return (text or "").replace("|", "\\|").replace("\n", " ")


def _job_name(j: dict) -> str:
    """The tag, or the start of the command for a job without one."""
    return _cell(trunc(j["tag"] or j["command"], 28))


def session_title(sid: str | None, _seen: dict = {}) -> str | None:  # noqa: B006 (cache)
    """The name the user gave a Claude session (/rename, or the remote-control
    name), following /clear back to the session it came from; None if none."""
    if not sid:
        return None
    if sid in _seen:
        return _seen[sid]
    _seen[sid] = None
    root = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "projects"
    title = parent = None
    for f in root.glob(f"*/{sid}.jsonl"):
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if '"custom-title"' not in line and '"derived-from"' not in line:
                        continue
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    if d.get("type") == "custom-title" and d.get("customTitle"):
                        title = d["customTitle"]
                    elif d.get("type") == "derived-from" and d.get("sessions"):
                        parent = d["sessions"][0].get("id")
        except OSError:
            pass
        break
    _seen[sid] = title or session_title(parent)
    return _seen[sid]


def _who(j: dict) -> str:
    """The job's Claude session name, else its project folder."""
    return _cell(trunc(session_title(j["session"]) or j["project"] or "", 22))


def status_md(con, s: dict, est: dict, est_spans: dict, why: dict, never: list[int]) -> list[str]:
    """`gpushift status` as Markdown tables, for chat apps that wrap the wide
    text layout (the /queue command shows this)."""
    now = time.time()
    mode = {"normal": "normal", "free": "**FREE** (queue paused, machine freed)",
            "soft": "**FREE --soft** (queue paused, jobs frozen)"}[s["mode"]]  # fmt: skip
    head = [f"**gpushift** · {mode}", "daemon running" if s["daemon"]["running"] else "**daemon NOT RUNNING**",
            f"slots {s['slots']['used']}/{s['slots']['total']}"]  # fmt: skip
    ram = s["ram"]
    if ram:
        r = f"RAM: jobs booked {ram['booked_mb'] / 1024:.1f} of {ram['budget_mb'] / 1024:.1f} GB allowed"
        head.append(r + (" (**overbooked**)" if ram["booked_mb"] > ram["budget_mb"] else ""))
    out = [" · ".join(head), "", "**Running now**", "",
           "| where | job | session | tag | ran / takes | note |", "|---|---|---|---|---|---|"]  # fmt: skip
    by_id = {j["id"]: j for j in s["running"]}

    def note(j):
        if j["stall"]:
            return f"**looks stuck**: {_cell(j['stall'])}"
        if j["state"] != "running":
            return j["state"]
        exp = j["expected_duration_s"]
        return "**over its estimate**" if exp and j["runtime_s"] > exp else ""

    def row(where, j):
        exp = j["expected_duration_s"]
        took = fmt_dur(j["runtime_s"]) + (f" / ~{fmt_dur(exp)}" if exp else "")
        return f"| {where} | {j['id']} | {_who(j)} | {_job_name(j)} | {took} | {note(j)} |"

    for g in s["gpus"]:
        mem = f" ({g['mem_used_mb'] / 1024:.1f}/{g['mem_total_mb'] / 1024:.1f} GB)" if g["mem_total_mb"] else ""
        where = f"GPU {g['index']} {short_gpu_name(g['name'] or '')}{mem}" + (" shared" if g["shared"] else "")
        if not g["jobs"]:
            out.append(f"| {where} | | | idle | | |")
        for k, jid in enumerate(g["jobs"]):
            out.append(row(where if k == 0 else "", by_id[jid]))
    cpu_jobs = [j for j in s["running"] if not j["gpus"]]
    for k, j in enumerate(cpu_jobs):
        out.append(row("CPU" if k == 0 else "", j))
    extra = [f"- outside the queue (session {r['session'][:4]}): {notify.outside_text(r)}" for r in s["outside"]]
    out += ["", *extra] if extra else []
    out.append("")
    if not s["queue"]:
        out.append("**Queue** empty")
    else:
        out += [f"**Queue** ({len(s['queue'])} waiting)", ""]
        startable = [j for j in s["queue"] if j["id"] not in never]
        if startable:
            out += ["| # | job | session | tag | takes | starts |", "|---|---|---|---|---|---|"]
        for j in startable:
            exp = j["expected_duration_s"]
            start = fmt_start(est.get(j["id"]), s["mode"], est_spans.get(j["id"]))
            if j["waiting_for"] and est.get(j["id"]) is None:
                start = "after job " + ", ".join(map(str, j["waiting_for"]))
            flag = " (resume)" if j["resume"] else ""
            out.append(
                f"| {j['position']} | {j['id']} | {_who(j)} | {_job_name(j)}{flag} | "
                f"{'~' + fmt_dur(exp) if exp else '?'} | {start} |"
            )
        if never:
            out += ["", "**Can't start yet**", ""] + [f"- {line}" for line in never_lines(never, why)]
    more = elsewhere_lines(s)
    if more:
        out += ["", "**Other machines**", "", "```text", *more[2:], "```"]
    if s["recent"]:
        ended = {r["id"]: r["ended_at"] for r in db.recent(con, 5)}
        out += [
            "",
            "**Finished recently**",
            "",
            "| job | session | tag | result | ran | ended |",
            "|---|---|---|---|---|---|",
        ]
        for j in s["recent"]:
            res = j["state"] if j["exit_code"] in (None, 0) else f"**{j['state']}** (exit {j['exit_code']})"
            end = ended.get(j["id"])
            out.append(
                f"| {j['id']} | {_who(j)} | {_job_name(j)} | {res} | {fmt_dur(j['runtime_s'])} | "
                f"{f'{fmt_dur(now - end)} ago ({fmt_clock(end)})' if end else '?'} |"
            )
    return out


def elsewhere_lines(s: dict) -> list[str]:
    """The part of `gpushift status` about other machines; nothing without them."""
    if not s["nodes"] and not s["elsewhere"]:
        return []
    out = ["", "Other machines"]
    for n in s["nodes"]:
        names = ", ".join(short_gpu_name(g["name"]) for g in n["gpus"]) or "no GPU"
        idle = f", {n['idle_gpus']} idle" if n["online"] and n["gpus"] and n["idle_gpus"] is not None else ""
        out.append(f"  {n['name']:<14} {node_state(n)}  ({names}{idle})")
        for j in s["elsewhere"]:
            if j["on_node"] == n["name"]:
                st = "waiting there" if j["state"] == "queued" else j["state"]
                if j["state"] != "queued" and not n["online"]:
                    st += "?"  # as last reported
                out.append(
                    f"    job {j['id']:<4} {st:<13} {j['preset']:<9} {trunc(j['tag'] or '', 14):<14} "
                    f"{fmt_dur(j['runtime_s']):>6}  {trunc(j['command'], 40)}"
                )
    for j in s["elsewhere"]:
        if not j["on_node"]:
            out.append(
                f"  job {j['id']:<4} waits for {j['node']:<12} {j['preset']:<9} {trunc(j['tag'] or '', 14):<14} "
                f"{trunc(j['command'], 40)}"
            )
    return out


def cmd_show(a) -> int:
    con = db.connect()
    j = job_public(con, get_job_or_fail(con, a.id))
    if a.json:
        _print_json(j)
    else:
        for k, v in j.items():
            print(f"{k:>20}: {v}")
    return 0


def cmd_priority(a) -> int:
    con = db.connect()
    get_job_or_fail(con, a.id)
    msg = control.to_front(con, a.id)
    if "moved" not in msg:
        raise CLIError(msg)
    print(msg)
    return 0


def cmd_swap(a) -> int:
    con = db.connect()
    with db.tx(con):
        x, y = get_job_or_fail(con, a.a), get_job_or_fail(con, a.b)
        for j in (x, y):
            if j["state"] != "queued":
                raise CLIError(f"job {j['id']} is {j['state']}, not queued")
        queue = db.queued(con)
        order = [q["id"] for q in queue]
        i, k = order.index(x["id"]), order.index(y["id"])
        order[i], order[k] = order[k], order[i]
        problem = control.order_problem(queue, order)
        if problem:
            raise CLIError(problem)
        db.update(con, x["id"], position=y["position"], prio=y["prio"])
        db.update(con, y["id"], position=x["position"], prio=x["prio"])
    print(f"swapped jobs {a.a} and {a.b}")
    return 0


def cmd_cancel(a) -> int:
    con = db.connect()
    rc = 0
    for jid in a.ids:
        msg = control.cancel(con, jid)
        print(msg)
        if "not found" in msg:
            rc = 1
    return rc


def cmd_retry(a) -> int:
    con = db.connect()
    with db.tx(con):
        j = get_job_or_fail(con, a.id)
        keep = (
            "preset",
            "n_gpus",
            "slots",
            "exclusive",
            "shared",
            "argv",
            "command",
            "shell",
            "cwd",
            "env",
            "tag",
            "project",
            "session",
            "eta_seconds",
            "resumable",
            "restartable",
            "vram_mb",
            "ram_mb",
            "only_gpus",
            "node",
        )
        jid = db.insert_job(
            con,
            state="queued",
            position=db.front_position(con) if a.priority else db.back_position(con),
            prio=int(a.priority),
            resume=int(a.resume),
            **{k: j[k] for k in keep},
        )
    paths.job_dir(jid).mkdir(parents=True, exist_ok=True)
    ensure_daemon()
    print(f"job {jid} queued (retry of job {a.id})")
    return 0


def _final(con, jid) -> dict | None:
    j = db.get_job(con, jid)
    return j if j and j["state"] in db.FINAL else None


def _emit(data: bytes) -> None:
    """Write job output. Logs written on Windows contain CRLF; normalize so the
    text-mode stdout does not turn them into CR CR LF."""
    if data:
        sys.stdout.write(data.replace(b"\r\n", b"\n").decode(errors="replace"))
        sys.stdout.flush()


def cmd_logs(a) -> int:
    con = db.connect()
    get_job_or_fail(con, a.id)
    f = paths.log_file(a.id)
    while not f.exists():
        if not a.follow or _final(con, a.id):
            print(f"(no output yet for job {a.id})")
            return 0
        time.sleep(0.5)
    with open(f, "rb") as fh:
        if a.tail:
            _emit(b"".join(fh.read().splitlines(keepends=True)[-a.tail :]))
        else:
            _emit(fh.read())
        if not a.follow:
            return 0
        try:
            while True:
                chunk = fh.read()
                if chunk:
                    _emit(chunk)
                elif _final(con, a.id):
                    _emit(fh.read())
                    return 0
                else:
                    time.sleep(0.5)
        except KeyboardInterrupt:
            return 0


def cmd_wait(a) -> int:
    if a.id is None:
        return wait_for_mine(a)
    con = db.connect()
    get_job_or_fail(con, a.id)
    deadline = None if a.timeout is None else time.time() + parse_duration(a.timeout)
    while True:
        j = _final(con, a.id)
        if j:
            ev = j["evictions"] or 0
            extra = (
                f"; it was evicted {ev}x (the user freed the GPUs, or RAM ran low) and resumed from its own checkpoint"
                if ev
                else ""
            )
            print(f"job {a.id} {j['state']} (exit code {j['exit_code']}{extra})")
            if j["state"] == "failed" and j["note"]:
                print(j["note"])
            quick = notify.quick_finish(j)
            if quick:
                print(f"Warning: {quick}.")
            with db.tx(con):  # the caller now knows; no need to notify the session again
                db.update(con, a.id, notified=1)
            return 0 if j["state"] == "done" else (j["exit_code"] or 1)
        with db.tx(con):
            stuck = db.take_stalled(con, None, a.id)
            ram = db.take_ram_warned(con, None, a.id)
        if stuck or ram:
            print(
                "\n\n".join(
                    ([notify.stall_for_agent(stuck)] if stuck else []) + ([notify.ram_for_agent(ram)] if ram else [])
                )
            )
            print(f"job {a.id} has not ended; run `gpushift wait {a.id}` again to keep waiting.")
            return 3
        if deadline and time.time() > deadline:
            print(f"job {a.id} still {db.get_job(con, a.id)['state']} (timed out waiting)")
            return 124
        time.sleep(1)


def wait_for_mine(a) -> int:
    """`gpushift wait` without a job id: wait until the next job this Claude
    session (or, outside Claude Code, this terminal user) submitted ends, and
    say how it went. Run in the background, it wakes an idle agent up."""
    session = os.environ.get("CLAUDE_CODE_SESSION_ID")
    con = db.connect()
    deadline = None if a.timeout is None else time.time() + parse_duration(a.timeout)

    def open_jobs() -> int:
        return con.execute(
            "SELECT COUNT(*) FROM jobs WHERE session IS ? AND state IN ('queued','running','frozen','evicting')",
            (session,),
        ).fetchone()[0]

    while True:
        # After /clear the jobs belong to the new session; a wait started before follows them.
        session = db.successor(con, session) or session
        with db.tx(con):
            rows = con.execute(
                "SELECT * FROM jobs WHERE session IS ? AND notified=0 AND state IN ('done','failed','cancelled') "
                "ORDER BY id",
                (session,),
            ).fetchall()
            ended = [db.decode(r) for r in rows]
            for j in ended:
                db.update(con, j["id"], notified=1)
            stuck = db.take_stalled(con, session)
            ram = db.take_ram_warned(con, session)
        warn = "\n\n".join(
            ([notify.stall_for_agent(stuck)] if stuck else []) + ([notify.ram_for_agent(ram)] if ram else [])
        )
        if warn and not ended:
            print(warn)
            print("It has not ended: run `gpushift wait` in the background again to hear when your next job ends.")
            return 0
        if warn:
            print(warn + "\n")
        if ended:
            print(notify.for_agent(ended))
            left = open_jobs()
            if left:
                print(
                    f"{left} more of your jobs {'are' if left != 1 else 'is'} queued or running: run `gpushift wait` "
                    "in the background again to hear when the next one ends."
                )
            return 0
        if not open_jobs():
            print("none of your jobs are queued or running")
            return 0
        if deadline and time.time() > deadline:
            print("timed out; your jobs are still queued or running")
            return 124
        time.sleep(2)


def _vram_summary(cfg) -> str:
    try:
        live = [g for g in gpus.query() if g.index in cfg.gpus]
    except gpus.GPUQueryError:
        return "(VRAM unknown)"
    return ", ".join(f"GPU {g.index} {g.mem_used / 1024:.1f}/{g.mem_total / 1024:.1f} GB" for g in live) or "(no GPUs)"


def cmd_free(a) -> int:
    cfg = load_cfg()
    con = db.connect()
    soft = a.soft or (cfg.free_mode_default == "soft" and not a.full)
    rep = control.free(con, soft)
    kind = "soft: everything frozen, VRAM stays allocated" if soft else "full"
    if rep["previous_mode"] != "normal":
        print(f"already in free mode ({rep['previous_mode']}); now {rep['mode']}")
    print(f"Free mode ON ({kind}). The queue is paused; nothing new will start.")
    by = {j["id"]: j for j in db.active(con)}

    def tag(jid):
        j = by.get(jid) or db.get_job(con, jid)
        return f"job {jid} ({j['tag']})"

    for jid in rep["evicting"]:
        print(f"  evicting:   {tag(jid)} - asked to checkpoint and exit")
    for jid in rep["restarting"]:
        print(f"  restarting: {tag(jid)} - stopped; it runs again from the front of the queue")
    for jid in rep["frozen"]:
        why = "" if soft else " (it can't checkpoint and isn't --restartable)"
        print(f"  frozen:     {tag(jid)} - paused, keeps its GPU memory{why}")
    for jid in rep["pending"]:
        print(f"  frozen:     {tag(jid)} - was just starting; it freezes itself")
    if not (rep["evicting"] or rep["restarting"] or rep["frozen"] or rep["pending"]):
        print("  no jobs were running")

    leaving = rep["evicting"] + rep["restarting"]
    if leaving and not a.no_wait:
        print(
            f"Waiting for jobs to leave the GPUs (up to {cfg.evict_timeout}s; Ctrl-C stops waiting, they still leave)..."
        )
        waiting = set(leaving)
        try:
            while waiting:
                time.sleep(1)
                control.enforce_evict_timeout(con, cfg.evict_timeout)
                for jid in list(waiting):
                    j = db.get_job(con, jid)
                    if j["state"] == "queued" and jid in rep["restarting"]:
                        print(f"  job {jid} stopped -> back at the front of the queue; it runs again on resume")
                        waiting.discard(jid)
                    elif j["state"] == "queued":
                        print(f"  job {jid} checkpointed and exited -> back at the front of the queue")
                        waiting.discard(jid)
                    elif j["state"] == "frozen":
                        print(f"  job {jid} did not exit within {cfg.evict_timeout}s -> frozen instead (VRAM held)")
                        waiting.discard(jid)
                    elif j["state"] in db.FINAL:
                        print(f"  job {jid} ended ({j['state']})")
                        waiting.discard(jid)
        except KeyboardInterrupt:
            print("  (stopped waiting)")
    print(f"VRAM in use now: {_vram_summary(cfg)}")
    _explain_frozen(con, cfg)
    print("Run `gpushift resume` to continue.")
    return 0


def _explain_frozen(con, cfg) -> None:
    """Say which GPUs frozen jobs keep memory on, and how to release it."""
    frozen = [j for j in db.active(con) if j["state"] == "frozen" and j["gpus"]]
    if not frozen:
        return
    try:
        live = {g.index: g for g in gpus.query()}
    except gpus.GPUQueryError:
        live = {}
    print("Frozen jobs keep their GPU memory:")
    for g in sorted({g for j in frozen for g in j["gpus"]}):
        mem = f" ({live[g].mem_used / 1024:.1f} GB in use)" if g in live else ""
        names = ", ".join(f"job {j['id']} ({j['tag']})" for j in frozen if g in j["gpus"])
        print(f"  GPU {g}{mem}: {names}")
    ids = " ".join(str(j["id"]) for j in frozen)
    print(f"To release it: gpushift cancel {ids}   (run it again later with: gpushift retry <id> --priority)")


def cmd_resume(a) -> int:
    con = db.connect()
    rep = control.resume(con)
    if rep["previous_mode"] == "normal" and not rep["resumed"]:
        print("not in free mode; nothing to resume")
        return 0
    print("Free mode OFF. The queue is running again.")
    for jid in rep["resumed"]:
        print(f"  resumed: job {jid}")
    for jid in rep["evicting"]:
        print(f"  job {jid} is still checkpointing; it will restart from the front of the queue")
    evicted = [j for j in db.queued(con) if j["resume"]]
    for j in evicted:
        print(f"  queued:  job {j['id']} will restart from its checkpoint")
    ensure_daemon()
    return 0


def cmd_start(a) -> int:
    if daemon.is_running():
        print("daemon already running")
        return 0
    if ensure_daemon(quiet=True):
        print("daemon started")
        return 0
    raise CLIError(f"daemon did not start; see {paths.daemon_log()}")


def cmd_stop(a) -> int:
    if daemon.stop():
        print("daemon stopped (running jobs keep running; queued jobs wait until it is started again)")
    else:
        print("daemon was not running")
    return 0


def cmd_daemon(a) -> int:
    return daemon.main()


def cmd_config(a) -> int:
    f = paths.config_file()
    if a.path:
        print(f)
        return 0
    if a.edit:
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(config.template(gpus.detect()))
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or ("notepad" if os.name == "nt" else "vi")
        return subprocess.call([*shlex.split(editor, posix=os.name != "nt"), str(f)])
    cfg = load_cfg()
    print(f"# {f}{'' if f.exists() else ' (not created yet; defaults shown)'}")
    if a.json:
        _print_json(cfg.to_dict())
    else:
        for k, v in cfg.to_dict().items():
            print(f"{k} = {v}")
    return 0


def cmd_init(a) -> int:
    print(f"gpushift {__version__} on {sys.platform}, python {sys.executable}")
    try:
        detected = gpus.query()
    except gpus.GPUQueryError as e:
        print(f"warning: {e}; continuing in CPU-only mode")
        detected = []
    if detected:
        for g in detected:
            print(f"  GPU {g.index}: {g.name}, {g.mem_total / 1024:.1f} GB ({g.mem_used / 1024:.1f} GB in use)")
    else:
        print("  no NVIDIA or AMD GPUs found -> CPU-only mode (only --cpu/--exclusive jobs)")
    f = paths.config_file()
    if f.exists() and not a.force:
        print(f"config: keeping existing {f}")
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(config.template(detected))
        print(f"config: wrote {f}")
    cfg = load_cfg()
    for g in cfg.detected:
        if g.free_perc < cfg.gpu_free_perc:
            print(
                f"  note: GPU {g.index} is only {g.free_perc:.0f}% free right now (display/other apps); jobs wait until "
                f">= {cfg.gpu_free_perc}% is free. Lower gpu_free_perc in the config if this is normal for it."
            )
    db.connect()
    print(f"state: {paths.state_dir()}")
    if not a.no_autostart:
        try:
            print(f"autostart: {autostart.install()}")
        except Exception as e:
            print(f"autostart: failed ({e}); start the daemon manually with `gpushift start`")
    print("daemon: running" if ensure_daemon(quiet=True) else f"daemon: FAILED to start (see {paths.daemon_log()})")
    print(f"\nReady: {len(cfg.gpus)} GPU(s), {cfg.slots} slots, shared GPU for --light: {cfg.shared_gpu}.")
    print("Try: gpushift submit --cpu -- python -c \"print('hello from gpushift')\"   then   gpushift status")
    return 0


def cmd_doctor(a) -> int:
    problems = 0

    def check(ok: bool | None, label: str, detail: str = "") -> None:
        nonlocal problems
        tag = {True: "ok  ", False: "FAIL", None: "warn"}[ok]
        if ok is False:
            problems += 1
        print(f"[{tag}] {label}{(': ' + detail) if detail else ''}")

    check(True, "gpushift", f"{__version__}, python {sys.version.split()[0]} at {sys.executable}")
    found = []
    try:
        found = gpus.query()
        check(
            True if found else None,
            "GPUs",
            ", ".join(f"{g.index}:{g.name} ({g.vendor})" for g in found) or "none found (CPU-only mode)",
        )
    except gpus.GPUQueryError as e:
        check(False, "GPUs", str(e))
    if not found and not os.environ.get("GPUSHIFT_FAKE_GPUS"):
        check(None, "GPU driver", "no NVIDIA or AMD GPU found; install the GPU driver to use GPUs")
    f = paths.config_file()
    try:
        cfg = config.load()
        check(
            True,
            "config",
            f"{f if f.exists() else 'defaults (no config file; run gpushift init)'}; gpus={cfg.gpus} slots={cfg.slots} shared_gpu={cfg.shared_gpu}",
        )
        for g in cfg.detected:
            if g.free_perc < cfg.gpu_free_perc:
                check(
                    None,
                    f"GPU {g.index} memory",
                    f"only {g.free_perc:.0f}% free (< gpu_free_perc={cfg.gpu_free_perc}); new jobs will not start on it",
                )
    except config.ConfigError as e:
        check(False, "config", str(e))
    try:
        con = db.connect()
        n = con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        check(True, "database", f"{paths.db_file()} ({n} jobs)")
        hb = db.get_kv(con, "daemon_heartbeat")
        running = daemon.is_running()
        if running:
            age = time.time() - hb if hb else None
            check(
                age is not None and age < 15,
                "daemon",
                f"running, last heartbeat {fmt_dur(age)} ago" if age is not None else "running, no heartbeat yet",
            )
        else:
            check(False, "daemon", "not running; start it with `gpushift start`")
        mode = db.get_mode(con)
        check(
            True if mode == "normal" else None,
            "mode",
            mode + ("" if mode == "normal" else " (queue paused; `gpushift resume`)"),
        )
    except Exception as e:
        check(False, "database", str(e))
    a_st = autostart.status()
    check(True if a_st else None, "autostart", a_st or "not registered (`gpushift init` registers it)")
    print("\nall good" if problems == 0 else f"\n{problems} problem(s)")
    return 0 if problems == 0 else 1


def cmd_hook(a) -> int:
    from . import hook

    return hook.main(a.event)


def cmd_autostart(a) -> int:
    print(autostart.install() if a.action == "on" else autostart.uninstall())
    return 0


def cmd_serve(a) -> int:
    con = db.connect()
    if a.off:
        db.set_kv(con, "serve", None)
        print("no longer listening for other machines (machines that joined keep the jobs they have)")
        return 0
    if a.listen:
        try:
            host, port = nodes.parse_listen(a.listen)
        except ValueError:
            raise CLIError(
                f"--listen {a.listen}: give an address of this machine, e.g. 100.64.0.5 or 100.64.0.5:{nodes.PORT}"
            ) from None
        if host in ("0.0.0.0", "::", "*"):
            raise CLIError(
                "listen on one address of this machine (its Tailscale, WireGuard or LAN address), not on all of them"
            )
        nodes.token(con)
        db.set_kv(con, "serve_state", None)
        db.set_kv(con, "serve", {"listen": f"[{host}]:{port}" if ":" in host else f"{host}:{port}"})
    serve = db.get_kv(con, "serve")
    if not serve:
        print("not listening for other machines. To let them take jobs from this one:")
        print("  gpushift serve --listen <an address of this machine on a network you trust>")
        return 0
    listen = serve["listen"]
    if not ensure_daemon():
        raise CLIError(f"the daemon did not start; see {paths.daemon_log()}")
    state = None
    for _ in range(50):  # the daemon opens the port within a tick
        state = db.get_kv(con, "serve_state")
        if state and state.get("listen") == listen:
            break
        time.sleep(0.1)
    if not state or state.get("listen") != listen or not state["ok"]:
        raise CLIError(f"cannot listen on {listen}: {(state or {}).get('error') or 'the daemon did not answer'}")
    print(f"listening for other machines on {listen}")
    print("On each machine that should run jobs for this one:")
    print(f"  gpushift join http://{listen} --token {nodes.token(con)}")
    print("Then send it jobs with `gpushift submit --node <its name> ...`; `gpushift nodes` shows who joined.")
    print("Messages are signed with the token but not encrypted: use a network you trust.")
    return 0


def cmd_token(a) -> int:
    con = db.connect()
    if a.new:
        print(nodes.token(con, new=True))
        print("Machines that joined with the old token are locked out until they join again.", file=sys.stderr)
    else:
        print(nodes.token(con))
    return 0


def cmd_join(a) -> int:
    con = db.connect()
    join = db.get_kv(con, "join")
    if a.leave:
        if not join:
            print("this machine has not joined another")
            return 0
        left = con.execute(
            "SELECT COUNT(*) FROM jobs WHERE origin=? AND state NOT IN ('done','failed','cancelled')", (join["url"],)
        ).fetchone()[0]
        db.set_kv(con, "join", None)
        db.set_kv(con, "join_state", None)
        print(f"left {join['url']}; this machine takes no more jobs from it")
        if left:
            print(
                f"{left} of its jobs are still here and keep running; it won't hear how they end. `gpushift status` shows them."
            )
        return 0
    if not a.url:
        if not join:
            print("this machine has not joined another. To run jobs for one: gpushift join <address> --token <token>")
            return 0
        st = db.get_kv(con, "join_state") or {}
        how = "connected" if st.get("ok") else f"NOT connected ({st.get('error') or 'no report sent yet'})"
        print(f"this machine ({join['name']}) runs jobs for {join['url']}: {how}")
        return 0
    if not a.token:
        raise CLIError("--token is needed: `gpushift serve` on the other machine prints the whole command")
    url, name = nodes.normalize_url(a.url), (a.name or nodes.host_name()).strip()
    if not name or name.lower() in (nodes.LOCAL, nodes.ANY) or not re.fullmatch(r"[\w.-]+", name):
        raise CLIError(f"--name {name!r}: use letters, digits, '-', '_' and '.' (not 'local' or 'any')")
    try:
        other = nodes.post(url, a.token, name, {"hello": True}, timeout=10)
    except nodes.SyncError as e:
        raise CLIError(str(e)) from e
    db.set_kv(con, "join_state", None)
    db.set_kv(con, "join", {"url": url, "token": a.token, "name": name})
    ok = ensure_daemon()
    print(f"joined {other.get('name') or url} as {name!r}: this machine now runs jobs it is sent from there")
    print("Jobs run in the same folder as on that machine, with this machine's environment.")
    print("`gpushift free` here pauses them like any other job; `gpushift join --leave` stops taking them.")
    if not ok:
        print(f"warning: the daemon did not start (see {paths.daemon_log()}); nothing runs until it does")
    return 0


def cmd_nodes(a) -> int:
    con = db.connect()
    if a.forget:
        with db.tx(con):
            gone = con.execute("DELETE FROM nodes WHERE name=?", (a.forget,)).rowcount
            jobs = db.on_node(con, a.forget) if gone else []
            for j in jobs:
                db.update(con, j["id"], state="failed", ended_at=time.time(), note=f"{a.forget} was removed (`gpushift nodes --forget`); `gpushift retry {j['id']}` runs it again")  # fmt: skip
        if not gone:
            raise CLIError(f"no machine named {a.forget!r} has joined")
        print(f"forgot {a.forget}" + (f"; {len(jobs)} job(s) it had are marked failed" if jobs else ""))
        print("It can join again while it has the token; `gpushift token --new` changes the token.")
        return 0
    rows = [node_public(n) for n in db.nodes(con)]
    jobs = [job_public(con, j) for j in db.elsewhere(con)]
    join, st = db.get_kv(con, "join"), db.get_kv(con, "join_state") or {}
    serve = db.get_kv(con, "serve")
    if a.json:
        _print_json(
            {
                "listen": serve["listen"] if serve else None,
                "nodes": rows,
                "jobs": jobs,
                "joined": {"url": join["url"], "name": join["name"], "connected": bool(st.get("ok")), "error": st.get("error")}
                if join
                else None,
            }
        )  # fmt: skip
        return 0
    if join:
        how = "connected" if st.get("ok") else f"NOT connected ({st.get('error') or 'no report sent yet'})"
        print(f"This machine ({join['name']}) runs jobs for {join['url']}: {how}")
    if serve:
        print(f"Listening for other machines on {serve['listen']}")
    lines = elsewhere_lines({"nodes": rows, "elsewhere": jobs})
    if lines:
        print("\n".join(lines[1:] if not (join or serve) else lines))
    elif not join:
        print("No other machines yet. `gpushift serve --listen <address>` lets them join this one.")
    return 0


def cmd_ui(a) -> int:
    cfg = load_cfg()
    if not cfg.ui_port:
        raise CLIError("the dashboard is turned off (ui_port = 0 in the config)")
    ensure_daemon()
    url = f"http://127.0.0.1:{cfg.ui_port}/"
    print(f"gpushift dashboard: {url}")
    if not a.no_open:
        import webbrowser

        webbrowser.open(url)
    return 0


# ---------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gpushift", description="Shared GPU job queue. Submit jobs instead of launching them directly."
    )
    p.add_argument("--version", action="version", version=f"gpushift {__version__}")
    sub = p.add_subparsers(dest="command", metavar="<command>")

    s = sub.add_parser(
        "submit",
        help="queue a job: gpushift submit --one -- python train.py",
        description="Queue a job. Presets: --light (share a GPU), --one (1 GPU), --two (all GPUs), "
        "--exclusive (whole machine), --cpu (no GPU).",
    )
    g = s.add_mutually_exclusive_group()
    for name in PRESETS:
        g.add_argument(f"--{name}", dest="preset", action="store_const", const=name)
    s.add_argument("--gpus", type=int, help="override the number of GPUs")
    s.add_argument("--slots", type=int, help="override the number of slots")
    s.add_argument(
        "--gpu",
        metavar="GPU",
        help="run only on this GPU, by number or part of its name, e.g. --gpu 0 or --gpu 1070 (several: --gpu 0,1). "
        "For timings that must be comparable; the job waits for that GPU even when another one is idle",
    )
    s.add_argument("--tag", help="label (default: project/repo name)")
    s.add_argument("--eta", help="expected runtime, e.g. 40m, 2h, 1h30m")
    s.add_argument(
        "--resumable",
        action="store_true",
        help="job checkpoints on SIGTERM/stop file (auto-detected with gpushift.checkpoint)",
    )
    s.add_argument(
        "--vram",
        help="GPU memory the job needs per GPU, e.g. 6G or 500M. Jobs with a known need may share a GPU "
        "(gpushift also learns it from earlier runs of the same command)",
    )
    s.add_argument(
        "--ram",
        help="RAM the job needs at its peak, e.g. 12G. Jobs only start when their RAM fits "
        "(gpushift also learns it from earlier runs of the same command; 2G is assumed if unknown)",
    )
    s.add_argument(
        "--restartable",
        action="store_true",
        help="safe to stop and run again (e.g. it skips work it already finished): `gpushift free` stops it "
        "and requeues it at the front instead of freezing it",
    )
    s.add_argument("--priority", action="store_true", help="put the job at the front of the queue (user only)")
    s.add_argument(
        "--after",
        action="append",
        metavar="JOB",
        help="start only after these jobs finished successfully, e.g. --after 12 or --after 12,13 "
        "(if one fails or is cancelled, this job is cancelled)",
    )
    s.add_argument("--no-start", action="store_true", help="do not auto-start the daemon")
    s.add_argument(
        "--node",
        metavar="MACHINE",
        help="run on another machine that joined this one (`gpushift nodes` lists them), or `any`: here or on one "
        "of them, whichever is free first. The job runs in the same folder there, with that machine's "
        "environment. Default: local (user only)",
    )
    s.add_argument("--json", action="store_true")
    s.add_argument("cmd", nargs=argparse.REMAINDER, help="command to run (after --)")
    s.set_defaults(func=cmd_submit)

    s = sub.add_parser("status", aliases=["st", "queue", "q"], help="show GPUs, running jobs and the queue")
    s.add_argument("--json", action="store_true", help="stable machine-readable output (schema 1)")
    s.add_argument("--short", action="store_true", help="omit recent jobs")
    s.add_argument("--md", action="store_true", help="Markdown tables, for chat apps")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("show", help="show one job's details")
    s.add_argument("id", type=int)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_show)

    s = sub.add_parser("priority", help="move a queued job to the front")
    s.add_argument("id", type=int)
    s.set_defaults(func=cmd_priority)

    s = sub.add_parser("swap", help="swap two queued jobs")
    s.add_argument("a", type=int)
    s.add_argument("b", type=int)
    s.set_defaults(func=cmd_swap)

    s = sub.add_parser("cancel", help="cancel queued or running jobs")
    s.add_argument("ids", type=int, nargs="+")
    s.set_defaults(func=cmd_cancel)

    s = sub.add_parser("retry", help="queue a copy of a finished/failed job")
    s.add_argument("id", type=int)
    s.add_argument("--priority", action="store_true")
    s.add_argument("--resume", action="store_true", help="set GPUSHIFT_RESUME=1 (continue from checkpoint)")
    s.set_defaults(func=cmd_retry)

    s = sub.add_parser("logs", help="print a job's output")
    s.add_argument("id", type=int)
    s.add_argument("-f", "--follow", action="store_true", help="keep printing until the job ends")
    s.add_argument("-n", "--tail", type=int, help="only the last N lines")
    s.set_defaults(func=cmd_logs)

    s = sub.add_parser(
        "wait",
        help="block until a job ends (exit code mirrors the job); without an id, until the next of your own jobs ends",
    )
    s.add_argument("id", type=int, nargs="?")
    s.add_argument("--timeout", help="give up after this long (e.g. 30m)")
    s.set_defaults(func=cmd_wait)

    s = sub.add_parser("free", help="pause the queue and free the GPUs (user only)")
    m = s.add_mutually_exclusive_group()
    m.add_argument("--soft", action="store_true", help="freeze everything (fast; VRAM stays allocated)")
    m.add_argument("--full", action="store_true", help="evict resumable jobs, freeze the rest (default)")
    s.add_argument("--no-wait", action="store_true", help="do not wait for evicted jobs to exit")
    s.set_defaults(func=cmd_free)

    s = sub.add_parser("resume", help="leave free mode: unfreeze jobs and restart the queue (user only)")
    s.set_defaults(func=cmd_resume)

    s = sub.add_parser("init", help="detect GPUs, write config, start the daemon, register autostart")
    s.add_argument("--force", action="store_true", help="overwrite an existing config")
    s.add_argument("--no-autostart", action="store_true")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("doctor", help="check the installation")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("config", help="show or edit the config")
    s.add_argument("--edit", action="store_true")
    s.add_argument("--path", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_config)

    s = sub.add_parser("start", help="start the daemon")
    s.set_defaults(func=cmd_start)
    s = sub.add_parser("stop", help="stop the daemon (jobs keep running)")
    s.set_defaults(func=cmd_stop)
    s = sub.add_parser("autostart", help="register/unregister the daemon at login")
    s.add_argument("action", choices=["on", "off"])
    s.set_defaults(func=cmd_autostart)
    s = sub.add_parser("ui", aliases=["dashboard"], help="open the web dashboard in your browser")
    s.add_argument("--no-open", action="store_true", help="only print the address")
    s.set_defaults(func=cmd_ui)

    s = sub.add_parser(
        "serve",
        help="let other machines take jobs from this one (user only)",
        description="Let other machines run jobs for this one. Prints the `gpushift join` command for them. "
        "Messages are signed with a token but not encrypted, so listen on a network you trust "
        "(Tailscale, WireGuard, your LAN, an SSH tunnel).",
    )
    s.add_argument("--listen", metavar="ADDR[:PORT]", help=f"address of this machine to listen on (port {nodes.PORT})")
    s.add_argument("--off", action="store_true", help="stop listening")
    s.set_defaults(func=cmd_serve)
    s = sub.add_parser("token", help="print the token other machines join with (user only)")
    s.add_argument("--new", action="store_true", help="replace it: machines that joined must join again")
    s.set_defaults(func=cmd_token)
    s = sub.add_parser(
        "join",
        help="run jobs for another machine (user only)",
        description="Run jobs for the machine at URL (which runs `gpushift serve`). They join this machine's own "
        "queue, behind its own jobs, and `gpushift free` pauses them like any other job.",
    )
    s.add_argument("url", nargs="?", help="address `gpushift serve` printed on the other machine")
    s.add_argument("--token", help="the token `gpushift serve` printed")
    s.add_argument("--name", help="what the other machine calls this one (default: its host name)")
    s.add_argument("--leave", action="store_true", help="stop taking jobs from it")
    s.set_defaults(func=cmd_join)
    s = sub.add_parser("nodes", help="show the machines that run jobs for this one, and their jobs")
    s.add_argument("--json", action="store_true")
    s.add_argument(
        "--forget", metavar="NAME", help="remove a machine that is gone for good; its jobs are marked failed"
    )
    s.set_defaults(func=cmd_nodes)

    s = sub.add_parser("daemon", help=argparse.SUPPRESS)
    s.set_defaults(func=cmd_daemon)
    s = sub.add_parser("hook", help=argparse.SUPPRESS)
    s.add_argument("event", nargs="?", default="pretooluse")
    s.set_defaults(func=cmd_hook)
    return p


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    # `gpushift submit [opts] -- cmd...`: split before argparse sees the command.
    cmd = None
    if argv and argv[0] == "submit" and "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1 :]
    p = build_parser()
    a = p.parse_args(argv)
    if cmd is not None:
        a.cmd = cmd
    if not getattr(a, "func", None):
        p.print_help()
        sys.exit(0)
    try:
        rc = a.func(a)
    except CLIError as e:
        print(f"gpushift: error: {e}", file=sys.stderr)
        rc = 2
    except KeyboardInterrupt:
        rc = 130
    sys.exit(rc)
