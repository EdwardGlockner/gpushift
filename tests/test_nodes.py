"""Jobs on other machines: one queue (`q`, which serves) and a second one that joined it (`rig`)."""

import json
import socket
import subprocess
import time

import pytest
from conftest import PY, ROOT, ticker

from gpushift import cli, db, hook, nodes


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Rig:
    """A second gpushift (own folder, own daemon) on this computer."""

    def __init__(self, home, q):
        self.home, self.q = home, q
        home.mkdir(parents=True)
        (home / "config.toml").write_text("ui_port = 0\n")
        self.env = dict(q.env, GPUSHIFT_HOME=str(home), GPUSHIFT_NODE_SYNC="0.2")

    def gpushift(self, *args, check=True):
        r = subprocess.run(
            [PY, "-m", "gpushift", *args], env=self.env, cwd=ROOT, capture_output=True, text=True, timeout=120
        )
        if check and r.returncode != 0:
            raise AssertionError(f"rig: gpushift {' '.join(args)} failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
        return r

    @property
    def con(self):
        return db.connect(self.home / "gpushift.db")

    def jobs(self) -> list[dict]:
        return [db.decode(r) for r in self.con.execute("SELECT * FROM jobs ORDER BY id")]

    def daemon_log(self) -> str:
        f = self.home / "daemon.log"
        return f.read_text(errors="replace") if f.exists() else "(none)"

    def stop(self):
        from gpushift import _proc

        self.gpushift("stop", check=False)  # `gpushift join` started its daemon
        for j in self.jobs():
            if j["state"] in db.ACTIVE:
                _proc.kill_tree(j["runner_pid"], j["runner_ctime"])
                _proc.kill_tree(j["pid"], j["pid_ctime"])


@pytest.fixture
def rig(q, tmp_path):
    """`q` serves and `rig` has joined it."""
    q.env.pop("CLAUDE_CODE_SESSION_ID", None)  # the tests act as the user, also when an agent runs them
    port = free_port()
    out = q.gpushift("serve", "--listen", f"127.0.0.1:{port}").stdout
    assert f"gpushift join http://127.0.0.1:{port} --token " in out
    r = Rig(tmp_path / "rig", q)
    r.url = f"http://127.0.0.1:{port}"
    r.gpushift("join", r.url, "--token", q.gpushift("token").stdout.strip(), "--name", "rig")
    try:
        q.wait_for(lambda: [n["name"] for n in db.nodes(q.con)] == ["rig"], what=f"rig to report\n{r.daemon_log()}")
        yield r
    finally:
        r.stop()


def hello(text: str) -> list[str]:
    return ["--", PY, "-c", f"print({text!r})"]


def test_job_runs_on_the_machine_that_joined(q, rig):
    jid = q.submit("--node", "rig", "--cpu", "--tag", "far", *hello("hello from the rig"))
    assert q.job(jid)["node"] == "rig"
    q.wait_state(jid, "done")
    j = q.job(jid)
    assert (j["on_node"], j["exit_code"]) == ("rig", 0)
    assert "hello from the rig" in q.log(jid)  # its output came back
    assert "done (exit code 0)" in q.log(jid)
    theirs = rig.jobs()
    assert [(t["origin_id"], t["state"], t["tag"]) for t in theirs] == [(jid, "done", "far")]
    q.wait_for(lambda: rig.jobs()[0]["origin_acked"] == 1, what="the rig to hear that its result arrived")
    assert f"job {jid} done" in q.gpushift("wait", str(jid)).stdout
    # this machine never ran it
    assert not any(j["id"] == jid for j in db.active(q.con))
    assert "Other machines" in q.gpushift("status").stdout and "rig" in q.gpushift("nodes").stdout


def test_status_shows_the_other_machine_and_its_jobs(q, rig):
    jid = q.submit("--node", "rig", "--one", *ticker())
    q.wait_state(jid, "running")
    s = json.loads(q.gpushift("status", "--json").stdout)
    assert [n["name"] for n in s["nodes"]] == ["rig"] and s["nodes"][0]["online"]
    assert len(s["nodes"][0]["gpus"]) == 2
    assert [(j["id"], j["on_node"], j["state"]) for j in s["elsewhere"]] == [(jid, "rig", "running")]
    assert s["running"] == [] and s["queue"] == []  # nothing of it is on this machine
    out = q.gpushift("status").stdout
    assert f"job {jid}" in out and "running" in out
    n = json.loads(q.gpushift("nodes", "--json").stdout)
    assert n["nodes"][0]["name"] == "rig" and n["listen"].startswith("127.0.0.1:")
    assert "connected" in rig.gpushift("nodes").stdout


def test_cancel_reaches_the_other_machine(q, rig):
    jid = q.submit("--node", "rig", "--one", *ticker())
    q.wait_state(jid, "running")
    assert "cancel sent to rig" in q.gpushift("cancel", str(jid)).stdout
    q.wait_state(jid, "cancelled")
    assert rig.jobs()[0]["state"] == "cancelled"


def test_free_on_the_other_machine_pauses_the_job_and_nothing_more_is_sent(q, rig):
    jid = q.submit("--node", "rig", "--one", *ticker())
    q.wait_state(jid, "running")
    rig.gpushift("free", "--soft", "--no-wait")
    q.wait_state(jid, "frozen")
    later = q.submit("--node", "rig", "--cpu", *hello("later"))
    time.sleep(1.5)
    assert q.job(later)["on_node"] is None  # its owner has the machine: it gets nothing new
    assert "paused (freed by its owner)" in q.gpushift("nodes").stdout
    rig.gpushift("resume")
    q.wait_state(jid, "running")
    q.wait_state(later, "done")


def test_a_job_keeps_running_while_this_machine_is_away(q, rig):
    code = "import time; print('start', flush=True); time.sleep(2.5); print('finished')"
    jid = q.submit("--node", "rig", "--cpu", "--", PY, "-c", code)
    q.wait_state(jid, "running")
    q.kill_daemon()  # the laptop goes to sleep
    q.wait_for(lambda: rig.jobs()[0]["state"] == "done", what="the job to end on the rig")
    assert q.state(jid) == "running"  # as far as this machine knows
    q.start()
    q.wait_state(jid, "done")
    assert "finished" in q.log(jid)
    assert len(rig.jobs()) == 1  # it ran once


def test_any_runs_wherever_there_is_room(q, rig):
    q.gpushift("free", "--soft")  # this machine is taken
    jid = q.submit("--node", "any", "--cpu", *hello("somewhere"))
    q.wait_state(jid, "done")
    assert q.job(jid)["on_node"] == "rig"
    q.gpushift("resume")
    here = q.submit("--node", "any", "--cpu", *hello("here"))
    q.wait_state(here, "done")  # either machine may take it; it runs once
    assert sum(1 for t in rig.jobs() if t["origin_id"] == here) == (1 if q.job(here)["on_node"] else 0)


def test_a_job_waits_for_the_job_it_comes_after(q, rig):
    first = q.submit("--one", *ticker(40))
    then = q.submit("--node", "rig", "--cpu", "--after", str(first), *hello("after"))
    q.wait_state(first, "running")
    time.sleep(1.0)
    assert q.job(then)["on_node"] is None
    q.wait_state(then, "done", timeout=30)
    assert q.job(first)["ended_at"] <= q.job(then)["ended_at"]


def test_node_must_have_joined_and_gpu_pins_stay_local(q, rig):
    r = q.gpushift("submit", "--no-start", "--node", "nobody", *hello("x"), check=False)
    assert r.returncode == 2 and "no such machine (joined: rig)" in r.stderr
    r = q.gpushift("submit", "--no-start", "--node", "rig", "--gpu", "0", *hello("x"), check=False)
    assert r.returncode == 2 and "cannot be combined with --node" in r.stderr
    # an agent may not pick the machine unless the user allows it
    q.env["CLAUDE_CODE_SESSION_ID"] = "sess"
    r = q.gpushift("submit", "--no-start", "--node", "rig", *hello("x"), check=False)
    assert r.returncode == 2 and "--node is the user's to choose" in r.stderr
    q.write_config("[nodes]\nagents = true\n")
    q.gpushift("submit", "--no-start", "--node", "rig", "--cpu", *hello("x"))


def test_default_node_from_the_config(q, rig):
    q.write_config('[nodes]\ndefault = "rig"\n')
    jid = q.submit("--cpu", *hello("by default"))
    assert q.job(jid)["node"] == "rig"
    assert q.job(q.submit("--node", "local", "--cpu", *hello("here")))["node"] is None


def test_wrong_token_cannot_join(q, rig):
    r = rig.gpushift("join", rig.url, "--token", "not-the-token", "--name", "other", check=False)
    assert r.returncode == 2 and "wrong token" in r.stderr
    r = rig.gpushift("join", "http://127.0.0.1:1", "--token", "x", check=False)
    assert r.returncode == 2 and "cannot reach" in r.stderr


def test_forget_fails_the_jobs_of_a_machine_that_is_gone(q, rig):
    jid = q.submit("--node", "rig", "--one", *ticker())
    q.wait_state(jid, "running")
    rig.stop()
    assert "1 job(s) it had are marked failed" in q.gpushift("nodes", "--forget", "rig").stdout
    assert q.state(jid) == "failed" and "gpushift retry" in q.job(jid)["note"]
    assert q.gpushift("nodes", "--forget", "rig", check=False).returncode == 2


# ---------------------------------------------------------------- without a second daemon


def report(seq: int, jobs=(), **cap) -> dict:
    capacity = dict(mode="normal", queued=0, active=0, gpus=2, idle_gpus=2, slots=6, slots_free=6, light_ok=True, vram_mb=8192)  # fmt: skip
    capacity.update(cap)
    return {"seq": seq, "now": time.time(), "info": {"gpus": [{}, {}], "slots": 6}, "capacity": capacity, "jobs": list(jobs)}  # fmt: skip


def queue_job(con, node="rig", **fields) -> int:
    base = dict(state="queued", preset="one", n_gpus=1, slots=2, position=db.back_position(con), argv=["x"], command="x", cwd=".", env={}, node=node)  # fmt: skip
    base.update(fields)
    with db.tx(con):
        return db.insert_job(con, **base)


def test_a_lost_reply_is_sent_again_and_old_reports_are_refused(q):
    con = q.con
    jid = queue_job(con)
    first = nodes.handle_sync(con, "rig", report(1))
    assert [s["origin_id"] for s in first["assign"]] == [jid] and db.get_job(con, jid)["on_node"] == "rig"
    again = nodes.handle_sync(con, "rig", report(2))  # it reports no such job: the reply never arrived
    assert [s["origin_id"] for s in again["assign"]] == [jid]
    with pytest.raises(nodes.SyncError):
        nodes.handle_sync(con, "rig", report(2))  # the same report once more
    # a job this queue doesn't know (any more) is to be dropped over there
    r = nodes.handle_sync(con, "rig", report(3, [{"origin_id": 999, "state": "running"}]))
    assert r["ack"] == [999] and r["cancel"] == [999]


def test_only_what_the_machine_can_start_now_is_handed_over(q):
    con = q.con
    two, one, light, cpu, big = (
        queue_job(con, preset="two", n_gpus=2),
        queue_job(con),
        queue_job(con, preset="light", slots=1),
        queue_job(con, preset="cpu", n_gpus=0, slots=1),
        queue_job(con, vram_mb=20000),
    )

    def handed(seq, **cap):
        got = [s["origin_id"] for s in nodes.handle_sync(con, "rig", report(seq, **cap))["assign"]]
        for jid in got:  # as if it ran and ended at once
            with db.tx(con):
                db.update(con, jid, state="done", ended_at=time.time())
        return got

    assert handed(1, mode="free") == []  # its owner has it
    assert handed(2, queued=1) == []  # it has jobs of its own waiting
    assert handed(3, active=1, idle_gpus=0, light_ok=False, slots_free=4) == [cpu]
    assert handed(4, active=1, idle_gpus=1, light_ok=False) == [one]  # `two` needs both GPUs, so it is passed
    assert handed(5, active=1, idle_gpus=0, light_ok=True) == [light]
    assert handed(6) == [two]
    assert handed(7) == []  # `big` needs more GPU memory than the machine has
    assert db.get_job(con, big)["on_node"] is None


def test_a_job_goes_only_where_its_ram_fits(q):
    con = q.con
    small, big, huge = queue_job(con), queue_job(con, ram_mb=12000), queue_job(con, ram_mb=90000)
    info = {"gpus": [{}, {}], "slots": 6, "ram_max_mb": 58000}

    def sync(seq, **cap):
        return [s["origin_id"] for s in nodes.handle_sync(con, "rig", dict(report(seq, **cap), info=info))["assign"]]

    # 3 GB left for jobs there: the 12 GB job stays, the one with no known need (counts as 2 GB) goes
    assert sync(1, ram_free_mb=3000) == [small]
    with db.tx(con):
        db.update(con, small, state="done", ended_at=time.time())
    assert sync(2, ram_free_mb=1000) == []
    assert db.get_job(con, big)["on_node"] is None
    # submitted for that machine alone, which can never start it: it fails with the reason
    j = db.get_job(con, huge)
    assert j["state"] == "failed" and "more than the 56.6 GB that machine has for jobs" in j["note"]
    assert sync(3, ram_free_mb=20000) == [big]
    # a machine that doesn't report its RAM (older gpushift) is not held back
    other = queue_job(con, ram_mb=12000)
    with db.tx(con):
        db.update(con, big, state="done", ended_at=time.time())
    assert [s["origin_id"] for s in nodes.handle_sync(con, "rig", report(4))["assign"]] == [other]


def test_a_job_without_ram_is_handed_over_by_what_its_earlier_runs_used(q):
    con = q.con
    queue_job(con, command="train", state="done", ended_at=time.time(), peak_ram_mb=10000)  # an earlier run
    again = queue_job(con, command="train")
    info = {"gpus": [{}, {}], "slots": 6, "ram_max_mb": 58000}

    def sync(seq, **cap):
        return nodes.handle_sync(con, "rig", dict(report(seq, **cap), info=info))["assign"]

    assert sync(1, ram_free_mb=3000) == []  # it would count as 2 GB if nobody knew it
    (spec,) = sync(2, ram_free_mb=20000)
    assert spec["origin_id"] == again and spec["ram_mb"] == 11756  # the peak and the usual margin: booked so there
    assert db.get_job(con, again)["ram_mb"] is None  # here it is still a job without --ram
    # the margin never asks for more than that machine has for jobs
    info["ram_max_mb"] = 10500
    (spec,) = sync(3)  # the reply was lost: it is told again
    assert spec["ram_mb"] == 10500


def test_the_end_is_recorded_only_once_all_output_has_arrived(q):
    import base64

    con = q.con
    jid = queue_job(con)
    nodes.handle_sync(con, "rig", report(1))
    done = {"origin_id": jid, "state": "done", "exit_code": 0, "total_runtime": 3.0, "log_size": 5, "log": None}
    r = nodes.handle_sync(con, "rig", report(2, [done]))
    assert r["ack"] == [] and r["log_at"] == {str(jid): 0} and db.get_job(con, jid)["state"] == "queued"
    piece = {"offset": 0, "data": base64.b64encode(b"hello").decode()}
    r = nodes.handle_sync(con, "rig", report(3, [dict(done, log=piece)]))
    assert r["ack"] == [jid] and q.log(jid) == "hello"
    j = db.get_job(con, jid)
    assert (j["state"], j["exit_code"], j["total_runtime"]) == ("done", 0, 3.0) and j["ended_at"]
    # the same piece again changes nothing
    nodes.handle_sync(con, "rig", report(4, [dict(done, log=piece)]))
    assert q.log(jid) == "hello"


def test_a_job_whose_folder_is_missing_fails_with_the_reason(q, tmp_path):
    from gpushift import config

    con = q.con
    spec = dict(origin_id=7, preset="cpu", n_gpus=0, slots=1, argv=["x"], command="x", shell=0, cwd=str(tmp_path / "no"), tag="t", project="p", eta_seconds=None, resumable=0, restartable=0, vram_mb=None, ram_mb=None, resume=0)  # fmt: skip
    nodes.accept(con, config.load(), "http://laptop:8238", spec)
    nodes.accept(con, config.load(), "http://laptop:8238", spec)  # told twice: taken once
    rows = [db.decode(r) for r in con.execute("SELECT * FROM jobs WHERE origin_id=7")]
    assert len(rows) == 1 and rows[0]["state"] == "failed" and "does not exist here" in rows[0]["note"]
    ok = dict(spec, origin_id=8, cwd=str(tmp_path), preset="two", n_gpus=5, slots=2)
    nodes.accept(con, config.load(), "http://laptop:8238", ok)
    j = db.decode(con.execute("SELECT * FROM jobs WHERE origin_id=8").fetchone())
    assert (j["state"], j["n_gpus"], j["origin"]) == ("queued", 2, "http://laptop:8238")  # all of *this* machine's GPUs


def test_signatures_and_addresses():
    sig = nodes.sign("tok", "report", "rig", "n1", b"{}")
    assert sig != nodes.sign("tok", "reply", "rig", "n1", b"{}")  # a report can't pass for a reply
    assert sig != nodes.sign("tok", "report", "rig", "n2", b"{}") != nodes.sign("other", "report", "rig", "n2", b"{}")
    assert nodes.parse_listen("100.64.0.5") == ("100.64.0.5", nodes.PORT)
    assert nodes.parse_listen("100.64.0.5:9000") == ("100.64.0.5", 9000)
    assert nodes.parse_listen("[fd7a::1]:9000") == ("fd7a::1", 9000)
    assert nodes.normalize_url("laptop") == f"http://laptop:{nodes.PORT}"
    assert nodes.normalize_url("http://laptop:9000/") == "http://laptop:9000"


def test_node_as_shown():
    n = {"name": "rig", "seen_at": 1000.0, "info": {"gpus": [{"name": "NVIDIA GeForce RTX 3090"}], "slots": 3, "capacity": {"mode": "free", "idle_gpus": 1}}}  # fmt: skip
    assert cli.node_state(cli.node_public(n, now=1005.0)) == "paused (freed by its owner)"
    assert cli.node_state(cli.node_public(n, now=1000.0 + 3600)) == "offline (last seen 1h00m ago)"


def test_agents_may_not_set_up_machines():
    for cmd in ("gpushift serve --listen 10.0.0.1", "gpushift join http://x --token y", "gpushift token"):
        assert hook.check(cmd).block, cmd
    assert not hook.check("GPUSHIFT_BY_USER=1 gpushift token").block
    assert not hook.check("gpushift nodes").block and not hook.check("gpushift serve --help").block


def test_listening_on_every_address_is_refused(q):
    r = q.gpushift("serve", "--listen", "0.0.0.0", check=False)
    assert r.returncode == 2 and "not on all of them" in r.stderr
    assert "not listening" in q.gpushift("serve").stdout
