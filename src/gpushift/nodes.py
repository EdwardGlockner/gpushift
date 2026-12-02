"""Jobs on other machines.

A machine that keeps a queue can let others take jobs from it
(`gpushift serve`); a machine that should run them joins it (`gpushift join`).
Every machine runs the ordinary gpushift daemon: a job handed over becomes an
ordinary job in the joined machine's own queue, so its runner, free/resume and
checkpointing work there as they do for local jobs.

The joined machine does all the calling. Every few seconds it POSTs a report
to ``/node/sync`` (what it has, what it could start, how the jobs it was given
are doing, the next piece of their output) and gets back the jobs to take, the
jobs to cancel and the jobs whose end has been recorded. Nothing is ever taken
back from a machine that falls silent: it keeps its jobs and reports them when
it is reachable again, so a job cannot run twice.

Requests and replies are signed with the shared token (HMAC-SHA256), which is
never sent. A report carries a number that only grows, so an old one cannot be
replayed, and a reply is tied to the request it answers. The content itself is
not encrypted: use a network you trust (Tailscale, WireGuard, an SSH tunnel).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import platform
import secrets
import socket
import socketserver
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__, config, control, db, paths
from .scheduler import RAM_UNKNOWN_MB, PresetError, preset_requirements

log = logging.getLogger("gpushift.daemon")

PORT = 8238
SYNC = float(os.environ.get("GPUSHIFT_NODE_SYNC", "3.0"))  # seconds between reports
OFFLINE_AFTER = max(30.0, 10 * SYNC)  # a machine not heard from for this long is shown as offline
LOG_CHUNK = 256 * 1024  # bytes of a job's output per report
MAX_BODY = 4 * 1024 * 1024
LOCAL = "local"
ANY = "any"

# What a report says about a job, copied to the job as it is kept here.
MIRRORED = ("paused_s", "total_runtime", "gpus", "attempts", "evictions", "resume", "peak_vram_mb", "peak_ram_mb")
# What a machine needs to know to run a job.
SPEC = (
    "preset", "n_gpus", "slots", "argv", "command", "shell", "cwd", "tag", "project", "eta_seconds",
    "resumable", "restartable", "vram_mb", "ram_mb", "resume",
)  # fmt: skip


class SyncError(Exception):
    pass


def host_name() -> str:
    return (socket.gethostname() or "machine").split(".")[0].lower()


def new_token() -> str:
    while True:
        t = secrets.token_urlsafe(24)
        if not t.startswith("-"):  # `join --token -abc` would read it as an option
            return t


def token(con, new: bool = False) -> str:
    t = None if new else db.get_kv(con, "node_token")
    if not t:
        t = new_token()
        db.set_kv(con, "node_token", t)
    return t


def sign(tok: str, kind: str, name: str, nonce: str, body: bytes) -> str:
    msg = b"\n".join((kind.encode(), name.encode(), nonce.encode(), body))
    return hmac.new(tok.encode(), msg, hashlib.sha256).hexdigest()


def parse_listen(text: str) -> tuple[str, int]:
    """'100.64.0.5', '100.64.0.5:9000' or '[::1]:9000' -> (host, port)."""
    text = text.strip()
    host, port = text, PORT
    if text.startswith("["):
        host, _, rest = text[1:].partition("]")
        port = int(rest[1:]) if rest.startswith(":") else PORT
    elif text.count(":") == 1:
        host, p = text.split(":")
        port = int(p)
    if not host or not 0 < port < 65536:
        raise ValueError(text)
    return host, port


def normalize_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if "://" not in url:
        url = "http://" + url
    scheme, _, rest = url.partition("://")
    if ":" not in rest.rsplit("]", 1)[-1]:
        url = f"{scheme}://{rest}:{PORT}"
    return url


# ---------------------------------------------------------------- the machine with the queue


def _spec(con, j: dict, most: int | None) -> dict:
    """What the machine is told about a job handed to it. Its RAM need is
    --ram, or what earlier runs of the command used (at most ``most``, what
    jobs can book there at all), so it is booked there at what it needs and
    not as a job nobody knows."""
    return {"origin_id": j["id"], **{k: j[k] for k in SPEC}, "ram_mb": control.ram_need(con, j, most)}


def _fits(j: dict, cap: dict, ram_mb: int | None = None) -> bool:
    """Whether the reporting machine could start the job right now.
    ``ram_mb``: the RAM it needs (None: unknown)."""
    if j.get("vram_mb") and cap.get("vram_mb") and j["vram_mb"] > cap["vram_mb"]:
        return False
    # RAM its jobs may still book (a machine with an older gpushift doesn't say).
    if cap.get("ram_free_mb") is not None and (ram_mb or RAM_UNKNOWN_MB) > cap["ram_free_mb"]:
        return False
    if j["preset"] in ("two", "exclusive"):  # all of that machine's GPUs: it must be empty
        return cap["active"] == 0 and cap["idle_gpus"] == cap["gpus"] and (cap["gpus"] > 0 or j["preset"] != "two")
    if j["n_gpus"] == 0:
        return cap["slots_free"] >= 1
    if j["preset"] == "light":
        return cap["light_ok"]
    return cap["idle_gpus"] >= j["n_gpus"] and cap["slots_free"] >= min(j["slots"], cap["slots"])


def _append_log(job_id: int, piece: dict | None) -> int:
    """Add the next piece of a job's output if it continues what is here.
    Returns the size of the output kept here."""
    f = paths.log_file(job_id)
    have = f.stat().st_size if f.exists() else 0
    if piece and piece.get("offset") == have and piece.get("data"):
        f.parent.mkdir(parents=True, exist_ok=True)
        data = base64.b64decode(piece["data"])
        with open(f, "ab") as fh:
            fh.write(data)
        have += len(data)
    return have


def handle_sync(con, name: str, r: dict, now: float | None = None) -> dict:
    """Take the report ``r`` of the machine ``name`` and answer it."""
    now = time.time() if now is None else now
    if r.get("hello"):  # `gpushift join` checking the address and the token
        return {"ok": True, "name": host_name(), "version": __version__}
    skew = now - float(r.get("now") or now)  # its clock against ours
    reply: dict = {"ok": True, "assign": [], "cancel": [], "ack": [], "log_at": {}}
    with db.tx(con):
        row = con.execute("SELECT seq FROM nodes WHERE name=?", (name,)).fetchone()
        seq = int(r.get("seq") or 0)
        if row is not None and seq <= row["seq"]:
            raise SyncError("this report is older than the last one")
        con.execute(
            "INSERT INTO nodes(name, first_seen, seen_at, seq, info) VALUES(?, ?, ?, ?, ?) "
            "ON CONFLICT(name) DO UPDATE SET seen_at=excluded.seen_at, seq=excluded.seq, info=excluded.info",
            (name, now, now, seq, json.dumps({**(r.get("info") or {}), "capacity": r.get("capacity")})),
        )
        reported = {int(rj["origin_id"]): rj for rj in r.get("jobs") or []}
        for oid, rj in reported.items():
            j = db.get_job(con, oid)
            if j is None or j["on_node"] != name:
                # Not a job of this queue (any more): it may stop and forget it.
                reply["ack"].append(oid)
                reply["cancel"].append(oid)
                continue
            if j["state"] in db.FINAL:
                reply["ack"].append(oid)
                continue
            have = _append_log(oid, rj.get("log"))
            reply["log_at"][str(oid)] = have
            state = rj["state"]
            fields = {k: rj[k] for k in MIRRORED if k in rj}
            if state in db.FINAL:
                if have < int(rj.get("log_size") or 0):
                    continue  # the rest of its output first, so nobody reading it misses the end
                fields.update(state=state, exit_code=rj.get("exit_code"), ended_at=now, note=rj.get("note"))
                reply["ack"].append(oid)
            else:
                started, frozen = rj.get("started_at"), rj.get("frozen_at")
                fields.update(
                    state=state,
                    started_at=None if started is None else started + skew,
                    frozen_at=None if frozen is None else frozen + skew,
                    note=rj.get("note"),
                )
                if j["cancel_requested"]:
                    reply["cancel"].append(oid)
            db.update(con, oid, **fields)
        most = (r.get("info") or {}).get("ram_max_mb")  # the most RAM a job can book there
        resent = False
        for j in db.on_node(con, name):
            if j["id"] not in reported:  # it never heard of the job (the reply was lost): tell it again
                reply["assign"].append(_spec(con, j, most))
                resent = True
        cap = r.get("capacity")
        waits = any(rj["state"] == "queued" for rj in reported.values())
        if cap and not resent and not waits and cap["mode"] == "normal" and cap["queued"] == 0:
            ready = db.unassigned(con, name)
            blocked = control.waiting_for(con, ready)
            for j in ready:
                if j["node"] == name and most is not None and (j.get("ram_mb") or 0) > most:
                    # Submitted for that machine alone, which can never start it (its config changed since).
                    why = f"{name}: it needs {j['ram_mb'] / 1024:.1f} GB RAM (--ram), more than the {most / 1024:.1f} GB that machine has for jobs"
                    db.update(con, j["id"], where_state="queued", state="failed", ended_at=now, note=why)
                    continue
                spec = _spec(con, j, most)
                if j["id"] in blocked or not _fits(j, cap, spec["ram_mb"]):
                    continue
                db.update(con, j["id"], where_state="queued", on_node=name, note=None)
                reply["assign"].append(spec)
                log.info("job %s handed to %s", j["id"], name)
                break  # one at a time: its next report says what else fits
    return reply


class Handler(BaseHTTPRequestHandler):
    server_version = "gpushift"

    def log_message(self, fmt, *args):  # keep the daemon log quiet
        pass

    def _reply(self, code: int, obj: dict, tok: str = "", name: str = "", nonce: str = "") -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if tok:
            self.send_header("X-Gpushift-Sig", sign(tok, "reply", name, nonce, body))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            name = self.headers.get("X-Gpushift-Node") or ""
            nonce = self.headers.get("X-Gpushift-Nonce") or ""
            if self.path != "/node/sync" or not 0 < n <= MAX_BODY or not name or not nonce:
                return self._reply(400, {"ok": False, "error": "bad request"})
            body = self.rfile.read(n)
            con = db.connect()
            try:
                tok = db.get_kv(con, "node_token")
                given = self.headers.get("X-Gpushift-Sig") or ""
                if not tok or not hmac.compare_digest(given, sign(tok, "report", name, nonce, body)):
                    return self._reply(403, {"ok": False, "error": "wrong token"})
                try:
                    return self._reply(200, handle_sync(con, name, json.loads(body)), tok, name, nonce)
                except SyncError as e:
                    return self._reply(409, {"ok": False, "error": str(e)}, tok, name, nonce)
            finally:
                con.close()
        except Exception as e:
            log.exception("report from another machine failed")
            try:
                self._reply(500, {"ok": False, "error": str(e)})
            except OSError:
                pass


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"  # as for the dashboard (ui.Server)
    daemon_threads = True

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def make_server(host: str, port: int) -> Server:
    class S(Server):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET

    return S((host, port), Handler)


class Listener:
    """Keeps the server for other machines as `gpushift serve` last set it
    (the "serve" key); the daemon calls ``check()`` every tick."""

    def __init__(self):
        self.listen: str | None = None
        self.server: Server | None = None

    def check(self, con) -> None:
        want = (db.get_kv(con, "serve") or {}).get("listen")
        if want == self.listen:
            return
        if self.server is not None:
            old = self.server
            threading.Thread(target=lambda: (old.shutdown(), old.server_close()), daemon=True).start()
            self.server = None
            log.info("no longer listening for other machines on %s", self.listen)
        self.listen = want
        state = {"listen": want, "ok": False, "error": None}
        if want:
            try:
                self.server = make_server(*parse_listen(want))
                threading.Thread(target=self.server.serve_forever, name="gpushift-nodes", daemon=True).start()
                state["ok"] = True
                log.info("listening for other machines on %s", want)
            except (OSError, ValueError) as e:
                state["error"] = str(e)
                log.warning("cannot listen for other machines on %s: %s", want, e)
        db.set_kv(con, "serve_state", state)


# ---------------------------------------------------------------- the machine that joined


def post(url: str, tok: str, name: str, report: dict, timeout: float = 15.0) -> dict:
    """Send a report and return the reply. Raises SyncError when the other side
    can't be reached, refuses the token, or its reply isn't signed with it."""
    body = json.dumps(report).encode()
    nonce = secrets.token_hex(16)
    req = urllib.request.Request(
        url + "/node/sync",
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-Gpushift-Node": name,
            "X-Gpushift-Nonce": nonce,
            "X-Gpushift-Sig": sign(tok, "report", name, nonce, body),
        },
    )
    try:
        # No proxy: the other machine is on a network of the user's own.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as res:
            data, sig = res.read(MAX_BODY + 1), res.headers.get("X-Gpushift-Sig") or ""
    except urllib.error.HTTPError as e:
        try:
            why = json.loads(e.read()).get("error") or e.reason
        except Exception:
            why = e.reason
        raise SyncError(f"{url} refused: {why}") from e
    except (OSError, ValueError) as e:
        raise SyncError(f"cannot reach {url}: {getattr(e, 'reason', e)}") from e
    if not hmac.compare_digest(sig, sign(tok, "reply", name, nonce, data)):
        raise SyncError(f"the reply from {url} is not signed with this token")
    return json.loads(data)


def describe(cfg, con) -> dict:
    live = {g.index: g for g in control.gpu_readings(con)}
    gpus = []
    for i in cfg.gpus:
        g = live.get(i)
        if g is not None:
            gpus.append({"index": i, "name": g.name, "mem_total_mb": g.mem_total, "mem_used_mb": g.mem_used, "util_pct": g.util})  # fmt: skip
    return {
        "version": __version__,
        "os": platform.system(),
        "gpus": gpus,
        "slots": cfg.slots,
        "ram_max_mb": control.ram_ceiling(cfg),  # the most RAM a job can book here; None = not checked
    }


def capacity(cfg, con) -> dict:
    """What this machine could start now, for the machine that hands out jobs."""
    active = db.active(con)
    busy = {g for j in active for g in (j["gpus"] or [])}
    ok = control.mem_ok(cfg, control.gpu_readings(con))
    idle = [g for g in cfg.gpus if g not in busy and (ok is None or g in ok)]
    light_only = {g for j in active if j["shared"] for g in (j["gpus"] or [])}
    slots_free = cfg.slots - sum(j["slots"] for j in active)
    shared = cfg.shared_gpu
    budget = control.daemon_ram(con) if cfg.ram_aware else None
    ram_free = (
        None if budget is None else max(0, budget - control.ram_booked_total(con, active, db.get_kv(con, "ram_max")))
    )
    return {
        "ram_free_mb": ram_free,  # RAM its jobs may still book; None = not checked
        "mode": db.get_mode(con),
        "queued": len(db.queued(con)),
        "active": len(active),
        "gpus": len(cfg.gpus),
        "idle_gpus": len(idle),
        "slots": cfg.slots,
        "slots_free": slots_free,
        # a --light job: its GPU is idle or has only other --light jobs
        "light_ok": shared is not None and slots_free >= 1 and (shared in idle or shared in light_only),
        "vram_mb": max((g.mem_total for g in cfg.detected), default=0),
    }


def accept(con, cfg, origin: str, spec: dict) -> None:
    """Put a job that was handed over in this machine's queue (once)."""
    oid = int(spec["origin_id"])
    with db.tx(con):
        row = con.execute("SELECT id FROM jobs WHERE origin=? AND origin_id=?", (origin, oid)).fetchone()
        if row is not None:  # we have it; make sure it is reported
            con.execute("UPDATE jobs SET origin_acked=0 WHERE id=?", (row["id"],))
            return
        preset, problem = spec["preset"], None
        fields = {k: spec.get(k) for k in SPEC if k not in ("n_gpus", "slots")}
        req = {"n_gpus": spec["n_gpus"], "slots": spec["slots"], "exclusive": preset == "exclusive", "shared": False}
        try:
            # "all GPUs" and "the whole machine" mean this machine's.
            own = preset in ("one", "cpu")
            req = preset_requirements(
                preset,
                len(cfg.gpus),
                cfg.slots,
                gpus=spec["n_gpus"] if own else None,
                slots=spec["slots"] if own else None,
            )
            if preset == "light" and cfg.shared_gpu is None:
                problem = "--light needs a shared GPU, but none is configured here"
        except PresetError as e:
            problem = str(e)
        if problem is None and not os.path.isdir(spec["cwd"]):
            problem = f"the folder {spec['cwd']} does not exist here (jobs run in the same folder on every machine)"
        common = dict(
            **fields,
            n_gpus=req["n_gpus"],
            slots=req["slots"],
            exclusive=int(req["exclusive"]),
            shared=int(req["shared"]),
            position=db.back_position(con),
            env=control.filtered_env(),
            origin=origin,
            origin_id=oid,
        )
        if problem:
            jid = db.insert_job(con, state="failed", ended_at=time.time(), note=f"{host_name()}: {problem}", **common)
        else:
            jid = db.insert_job(con, state="queued", **common)
    paths.job_dir(jid).mkdir(parents=True, exist_ok=True)
    log.info("job %s taken from %s (its job %s)%s", jid, origin, oid, f": {problem}" if problem else "")


def _log_piece(job_id: int, offset: int | None) -> tuple[int, dict | None]:
    f = paths.log_file(job_id)
    try:
        size = f.stat().st_size
        if offset is None or offset >= size:
            return size, None
        with open(f, "rb") as fh:
            fh.seek(offset)
            return size, {"offset": offset, "data": base64.b64encode(fh.read(LOG_CHUNK)).decode()}
    except OSError:
        return 0, None


class Worker:
    """The joined machine's side: one report, and what the reply asks for."""

    def __init__(self):
        self.seq = 0
        self.log_at: dict[int, int] = {}  # origin job id -> bytes of its output the other side has

    def report(self, con, cfg, url: str) -> dict:
        jobs = []
        for r in con.execute("SELECT * FROM jobs WHERE origin=? AND origin_acked=0 ORDER BY id", (url,)):
            j = db.decode(r)
            size, piece = _log_piece(j["id"], self.log_at.get(j["origin_id"]))
            d = {k: j[k] for k in ("origin_id", "state", "started_at", "frozen_at", "exit_code", "note", *MIRRORED)}
            jobs.append({**d, "log_size": size, "log": piece})
        self.seq = max(self.seq + 1, int(time.time() * 1000))
        return {"seq": self.seq, "now": time.time(), "info": describe(cfg, con), "capacity": capacity(cfg, con), "jobs": jobs}  # fmt: skip

    def apply(self, con, cfg, url: str, reply: dict) -> bool:
        """Returns whether another report should follow at once (more output to send)."""
        for oid in reply.get("cancel") or []:
            row = con.execute("SELECT id, state FROM jobs WHERE origin=? AND origin_id=?", (url, oid)).fetchone()
            if row is not None and row["state"] not in db.FINAL:
                log.info("job %s: %s", row["id"], control.cancel(con, row["id"]))
        acked = [int(i) for i in reply.get("ack") or []]
        if acked:
            with db.tx(con):
                for oid in acked:
                    con.execute("UPDATE jobs SET origin_acked=1 WHERE origin=? AND origin_id=?", (url, oid))
                    self.log_at.pop(oid, None)
        for spec in reply.get("assign") or []:
            accept(con, cfg, url, spec)
        more = False
        for oid, at in (reply.get("log_at") or {}).items():
            self.log_at[int(oid)] = int(at)
            row = con.execute("SELECT id FROM jobs WHERE origin=? AND origin_id=?", (url, int(oid))).fetchone()
            if row is not None:
                f = paths.log_file(row["id"])
                more = more or (f.exists() and f.stat().st_size > int(at))
        return more

    def once(self, con) -> bool:
        """One report, if this machine has joined another. Returns whether to report again at once."""
        join = db.get_kv(con, "join")
        if not join:
            return False
        url = join["url"]
        try:
            cfg = config.load()
            reply = post(url, join["token"], join["name"], self.report(con, cfg, url))
            more = self.apply(con, cfg, url, reply)
            state = {"ok": True, "at": time.time(), "error": None}
        except (SyncError, config.ConfigError) as e:
            more, state = False, {"ok": False, "at": time.time(), "error": str(e)}
        prev = db.get_kv(con, "join_state") or {}
        if prev.get("ok") != state["ok"] or prev.get("error") != state["error"]:
            log.log(logging.INFO if state["ok"] else logging.WARNING, "%s: %s", url, state["error"] or "connected")
        if state["ok"]:
            state["since"] = prev.get("since") if prev.get("ok") else state["at"]
        else:
            state["last_ok"] = prev.get("at") if prev.get("ok") else prev.get("last_ok")
        db.set_kv(con, "join_state", state)
        return more

    def run(self) -> None:
        con = db.connect()
        while True:
            more = False
            try:
                more = self.once(con)
            except Exception:  # whatever happens, keep reporting
                log.exception("report to the joined machine failed")
            time.sleep(0.05 if more else SYNC)


def start_worker() -> None:
    threading.Thread(target=Worker().run, name="gpushift-join", daemon=True).start()
