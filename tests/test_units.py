import os
import signal

import pytest

from gpushift import checkpoint, cli, config


@pytest.mark.parametrize(
    "s,sec",
    [("40m", 2400), ("1h30m", 5400), ("90s", 90), ("2h", 7200), ("1.5h", 5400), ("10", 600), ("1d", 86400)],
)
def test_parse_duration(s, sec):
    assert cli.parse_duration(s) == sec


@pytest.mark.parametrize("s", ["abc", "10x", "m10", "1h junk"])
def test_parse_duration_bad(s):
    with pytest.raises(cli.CLIError):
        cli.parse_duration(s)


def test_fmt_dur():
    assert cli.fmt_dur(5) == "5s"
    assert cli.fmt_dur(125) == "2m"
    assert cli.fmt_dur(3700) == "1h01m"
    assert cli.fmt_dur(None) == "?"


def test_config_defaults_scale(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSHIFT_HOME", str(tmp_path))
    from gpushift.gpus import GPU

    two = [GPU(0, "a", 8192, 0), GPU(1, "b", 6144, 0)]
    c = config.load(two)
    assert (c.gpus, c.slots, c.shared_gpu) == ([0, 1], 6, 1)
    four = [GPU(i, "x", 1, 0) for i in range(4)]
    c = config.load(four)
    assert (c.slots, c.shared_gpu) == (12, 3)
    c = config.load([])
    assert c.gpus == [] and c.shared_gpu is None and c.slots >= 1


def test_config_file_and_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSHIFT_HOME", str(tmp_path))
    from gpushift.gpus import GPU

    two = [GPU(0, "a", 8192, 0), GPU(1, "b", 6144, 0)]
    (tmp_path / "config.toml").write_text(config.template(two))
    assert config.load(two).slots == 6  # template is all comments
    (tmp_path / "config.toml").write_text("slots = 5\nshared_gpu = 0\n[hook]\nallow = ['x']\n")
    c = config.load(two)
    assert (c.slots, c.shared_gpu, c.hook.allow) == (5, 0, ["x"])
    (tmp_path / "config.toml").write_text("shared_gpu = 5\n")
    with pytest.raises(config.ConfigError):
        config.load(two)
    (tmp_path / "config.toml").write_text("gpus = [0, 3]\n")
    with pytest.raises(config.ConfigError):
        config.load(two)


def test_checkpoint_stop_file(tmp_path, monkeypatch):
    checkpoint._reset_for_tests()
    stop = tmp_path / "stop"
    monkeypatch.setenv("GPUSHIFT_STOP_FILE", str(stop))
    monkeypatch.setenv("GPUSHIFT_JOB_DIR", str(tmp_path / "job"))
    assert not checkpoint.should_stop(poll_interval=0)
    assert (tmp_path / "job" / "resumable").exists()
    stop.touch()
    assert checkpoint.should_stop(poll_interval=0)
    checkpoint._reset_for_tests()


@pytest.mark.skipif(os.name == "nt", reason="SIGTERM to self is not catchable on Windows")
def test_checkpoint_sigterm(monkeypatch):
    checkpoint._reset_for_tests()
    monkeypatch.delenv("GPUSHIFT_STOP_FILE", raising=False)
    old = signal.getsignal(signal.SIGTERM)
    try:
        assert not checkpoint.should_stop()
        os.kill(os.getpid(), signal.SIGTERM)
        assert checkpoint.should_stop()
    finally:
        signal.signal(signal.SIGTERM, old)
        checkpoint._reset_for_tests()


def test_latest_checkpoint_and_atomic(tmp_path):
    assert checkpoint.latest_checkpoint(tmp_path / "missing") is None
    assert checkpoint.latest_checkpoint(tmp_path) is None
    a = tmp_path / "step1.pt"
    a.write_text("1")
    os.utime(a, (1, 1))
    with checkpoint.atomic_path(tmp_path / "step2.pt") as tmp:
        tmp.write_text("2")
    (tmp_path / "step3.pt.gpushift-tmp").write_text("partial")
    assert checkpoint.latest_checkpoint(tmp_path).name == "step2.pt"
    assert checkpoint.latest_checkpoint(tmp_path, "step1*").name == "step1.pt"


def test_resuming(monkeypatch):
    monkeypatch.setenv("GPUSHIFT_RESUME", "1")
    assert checkpoint.resuming()
    monkeypatch.setenv("GPUSHIFT_RESUME", "0")
    assert not checkpoint.resuming()


@pytest.mark.parametrize(
    "command, expected",
    [
        (r"python\.venv\Scripts\python.exe train.py && echo ok", True),
        (r"C:\envs\ml\python.exe train.py", True),
        (r".\run.bat --fast", True),
        ("python /c/Users/me/train.py > log.txt 2>&1 && cp a.csv out/", False),
        ("python C:/Users/me/train.py && python eval.py", False),
        ('echo "a \\"quoted\\" word" && python train.py', False),
    ],
)
def test_windows_style(command, expected):
    assert cli.windows_style(command) is expected


def test_half_quoted_command_is_rejected():
    with pytest.raises(cli.CLIError, match="contains spaces"):
        cli.check_program_name(["python run.py exp_a 1", "mode=static"])
    cli.check_program_name(["python", "run.py", "exp_a", "1"])  # separate words
    cli.check_program_name(["python run.py exp_a 1"])  # one shell string


def test_time_left_once_overdue():
    from gpushift import control

    j = {"eta_seconds": 600, "total_runtime": 0.0, "state": "running", "started_at": 1000.0}
    assert control.time_left(None, j, now=1100.0) == 500.0
    # past its estimate with no history: a fifth of how long it has run, at least 5 min
    assert control.time_left(None, j, now=4000.0) == 600.0
    assert control.time_left(None, j, now=1700.0) == control.OVERRUN_MIN_SECONDS
    assert control.time_left(None, {**j, "eta_seconds": 60}, now=1100.0) == control.OVERRUN_MIN_SECONDS
    resumed = {"eta_seconds": 600, "total_runtime": 400.0, "state": "queued", "started_at": None}
    assert control.time_left(None, resumed, now=0.0) == 200.0


def test_time_left_once_overdue_uses_longer_earlier_runs(tmp_path):
    from gpushift import control, db

    con = db.connect(tmp_path / "q.db")
    for rt in (600, 600, 600, 1500, 2100, 2400):  # median 1050; three runs went past 1200 s
        db.insert_job(
            con, state="done", preset="one", n_gpus=1, slots=2, position=0.0, argv=["x"], command="x", cwd=".",
            env={}, total_runtime=float(rt), ended_at=float(rt),
        )  # fmt: skip
    j = {"eta_seconds": None, "command": "x", "project": None, "total_runtime": 0.0, "state": "running",
         "started_at": 10_000.0}  # fmt: skip
    assert control.time_left(con, j, now=11_000.0) == 50.0  # still inside the median
    assert control.time_left(con, j, now=11_200.0) == 900.0  # median of 300, 900, 1200 left
    assert control.time_left(con, j, now=13_000.0) == 600.0  # longer than any run: a fifth more
    assert control.time_left(con, {**j, "command": "new"}, now=13_000.0) is None  # no estimate at all


def _done(con, command, gpu, runtime, **kw):
    from gpushift import db

    db.insert_job(
        con, state="done", preset="one", n_gpus=1, slots=2, position=0.0, argv=[command], command=command, cwd=".",
        env={}, gpus=[gpu], total_runtime=float(runtime), ended_at=float(runtime), **kw,
    )  # fmt: skip


def test_estimates_depend_on_which_gpu_the_job_runs_on(tmp_path):
    from gpushift import control, db

    con = db.connect(tmp_path / "q.db")
    assert control.gpu_speeds(con) == {}
    for gpu, rt in ((0, 100), (0, 110), (1, 200), (1, 220)):  # "a" takes twice as long on GPU 1
        _done(con, "a", gpu, rt)
    _done(con, "b", 0, 300)  # "b" only ran on GPU 0
    _done(con, "a", 1, 5000, evictions=1)  # evicted runs may have moved GPU: not used for speeds
    speeds = control.gpu_speeds(con)
    assert speeds == {0: 1.0, 1: 2.0}

    b = {"eta_seconds": None, "command": "b", "project": None, "total_runtime": 0.0, "state": "queued",
         "started_at": None, "gpus": None, "n_gpus": 1, "id": 7}  # fmt: skip
    assert control.expected_duration(con, b) == 300.0  # GPU unknown: as before
    assert control.expected_duration(con, b, [0], speeds) == 300.0
    assert control.expected_duration(con, b, [1], speeds) == 600.0  # scaled by GPU 1's speed
    assert control.per_gpu_durations(con, [b], [0, 1], speeds, now=0.0) == {7: {0: 300.0, 1: 600.0}}
    assert control.per_gpu_durations(con, [{**b, "eta_seconds": 60}], [0, 1], speeds, now=0.0) == {}
    # a running job's time left is for the GPU it runs on
    on1 = {**b, "state": "running", "started_at": 1000.0, "gpus": [1]}
    assert control.time_left(con, on1, now=1100.0, speeds=speeds) == 500.0
    assert control.time_left(con, on1, now=1100.0) == 200.0  # no speeds: GPU-blind
    # runs on exactly that GPU win over scaling
    a_on1 = {**on1, "command": "a"}
    assert control.expected_duration(con, a_on1, [1], speeds) == 220.0  # median of 200, 220, 5000
    # learned again once another job finishes
    _done(con, "b", 1, 900)
    assert control.gpu_speeds(con)[1] == 2.5  # median of a: 2.0 and b: 3.0


def test_eta_is_scaled_by_how_long_jobs_ran_compared_with_it(tmp_path):
    from gpushift import control, db

    con = db.connect(tmp_path / "q.db")
    j = {"eta_seconds": 1000, "command": "new", "project": "p", "total_runtime": 0.0, "state": "queued",
         "started_at": None}  # fmt: skip
    for _ in range(4):
        _done(con, "x", 0, 700, eta_seconds=1000, project="p")
    assert control.expected_duration(con, j) == 1000.0  # too few runs yet
    _done(con, "x", 0, 700, eta_seconds=1000, project="p")
    assert control.expected_duration(con, j) == 700.0  # agents' --eta runs 30% long
    # another project with its own runs uses those; one without uses all projects
    for _ in range(5):
        _done(con, "y", 0, 2000, eta_seconds=1000, project="q")
    assert control.expected_duration(con, {**j, "project": "q"}) == 2000.0
    assert control.expected_duration(con, {**j, "project": "other"}) == 1350.0  # median over all 10
    # evicted runs, failed runs and runs without --eta don't count; the factor is clamped
    for _ in range(5):
        _done(con, "z", 0, 9000, eta_seconds=100, project="r", evictions=1)
        _done(con, "z", 0, 100_000, eta_seconds=100, project="s")
    assert control.eta_factor(con, "r") == control.eta_factor(con, "other")
    assert control.eta_factor(con, "s") == control.ETA_FACTOR_RANGE[1]
    assert control.eta_factor(None, "p") == 1.0


def test_span_is_the_middle_half_unless_that_says_nothing():
    from gpushift import control

    assert control._span([1, 2, 3, 4, 5]) == (2, 3, 4)
    assert control._span([1, 2, 3, 4]) == (2.5, 2.5, 2.5)  # too few runs: no span
    assert control._span([1, 1, 2, 10, 10]) == (2, 2, 2)  # 1-10: wider than 3x, so no span


def test_fmt_start_with_a_span(monkeypatch):
    now = 1_800_000_000.0
    monkeypatch.setattr(cli.time, "time", lambda: now)
    assert cli.fmt_start(now + 3600, "normal") == f"~1h00m ({cli.fmt_clock(now + 3600)})"
    span = (now + 1800, now + 5400)
    assert cli.fmt_start(now + 3600, "normal", span) == (
        f"~1h00m ({cli.fmt_clock(now + 1800)}-{cli.fmt_clock(now + 5400)})"
    )
    assert cli.fmt_start(now, "normal", (now, now + 1800)) == f"~0s (now-{cli.fmt_clock(now + 1800)})"
    assert cli.fmt_start(now + 3600, "free", span) == "paused"


def test_ram_need_booking_and_budget(tmp_path):
    from gpushift import control, db
    from gpushift.scheduler import RAM_UNKNOWN_MB

    con = db.connect(tmp_path / "q.db")
    for peak in (3000, 5000):
        db.insert_job(
            con, state="done", preset="cpu", n_gpus=0, slots=1, position=0.0, argv=["x"], command="x", cwd=".",
            env={}, peak_ram_mb=peak, ended_at=1.0,
        )  # fmt: skip
    j = {"command": "x", "project": None}
    assert control.ram_need(con, j) == int(5000 * control.PACK_MARGIN + control.PACK_EXTRA_MB)
    assert control.ram_need(con, {**j, "ram_mb": 12000}) == 12000  # --ram wins
    assert control.ram_need(con, {**j, "command": "new"}) is None
    # the margin never makes a job that ran here need more than jobs can book at all
    assert control.ram_need(con, j, cap=5500) == 5500
    assert control.ram_need(con, {**j, "ram_mb": 12000}, cap=5500) == 12000  # what the user asked for stands
    # Running jobs: never booked below what they use or already peaked at.
    assert control.ram_booked(4000, {"peak_ram_mb": 7000}, 1000) == 7000
    assert control.ram_booked(4000, {"peak_ram_mb": None}, 1000) == 4000
    assert control.ram_booked(None, {"peak_ram_mb": None}, 500) == RAM_UNKNOWN_MB  # may still grow
    assert control.ram_booked(None, {"peak_ram_mb": None}, 9000) == 9000
    assert control.ram_booked(None, {"peak_ram_mb": None}, None) is None
    # After half an hour: booked near its peak so far, not at a generous --ram or the default.
    old = {"peak_ram_mb": 1500, "state": "running", "started_at": 1000.0, "total_runtime": 0.0}
    near = int(1500 * control.PACK_MARGIN + control.PACK_EXTRA_MB)
    assert control.ram_booked(3072, old, 600, now=4600.0) == near
    assert control.ram_booked(3072, old, 600, now=1600.0) == 3072  # too early to tell
    assert control.ram_booked(None, old, 600, now=4600.0) == near
    assert control.ram_booked(1000, old, 600, now=4600.0) == 1500  # never below what it used
    # 32 GB, 20 GB in use of which jobs use 12 GB: 8 GB is other programs; 10% reserve.
    assert control.ram_capacity(32000, 20000, {1: 8000, 2: 4000}, 10) == 28800 - 8000
    assert control.ram_capacity(32000, 31000, {}, 10) == 0


def test_time_spent_frozen_does_not_count_as_run_time():
    from gpushift import control

    j = {"total_runtime": 50.0, "state": "frozen", "started_at": 1000.0, "frozen_at": 1100.0, "paused_s": 0.0}
    assert control.ran(j, now=1700.0) == 150.0  # 100 s run before the freeze, plus 50 s from an earlier attempt
    j |= control.unfreeze(j, 1700.0)
    j["state"] = "running"
    assert j["paused_s"] == 600.0 and j["frozen_at"] is None
    assert control.ran(j, now=1800.0) == 250.0
    assert control.time_left(None, {**j, "eta_seconds": 1000}, now=1800.0) == 750.0


def test_dashboard_log_shows_the_end_and_the_last_state_of_progress_bars(tmp_path, monkeypatch):
    from gpushift import paths, ui

    monkeypatch.setattr(paths, "log_file", lambda jid: tmp_path / f"{jid}.log")
    (tmp_path / "7.log").write_bytes(b"start\r\nstep 1/3\rstep 2/3\rstep 3/3\r\ndone\n")
    assert ui.log_tail(7)["text"] == "start\nstep 3/3\ndone\n"
    monkeypatch.setattr(ui, "LOG_TAIL", 10)
    r = ui.log_tail(7)
    assert r["truncated"] and r["text"] == "done\n"
    assert ui.log_tail(8) == {"id": 8, "path": str(tmp_path / "8.log"), "text": "", "truncated": False}


def test_old_database_gets_new_columns(tmp_path):
    import sqlite3

    from gpushift import db

    f = tmp_path / "old.db"
    old = sqlite3.connect(f)
    old.execute("CREATE TABLE jobs (id INTEGER PRIMARY KEY, state TEXT NOT NULL, ended_at REAL)")
    old.execute("INSERT INTO jobs (id, state) VALUES (1, 'queued')")
    old.commit()
    old.close()
    con = db.connect(f)
    assert con.execute("SELECT restartable FROM jobs WHERE id=1").fetchone()[0] == 0
    # What every status asks once per job is answered from an index alone.
    plan = con.execute("EXPLAIN QUERY PLAN SELECT COUNT(*), MAX(ended_at) FROM jobs WHERE state='done'").fetchone()
    assert "COVERING INDEX jobs_state_ended" in plan["detail"]


def _queue_db(tmp_path, jobs):
    """A queue database with (session, eta_seconds, prio) jobs submitted in order."""
    from gpushift import db

    con = db.connect(tmp_path / "q.db")
    for k, (session, eta, prio) in enumerate(jobs, 1):
        db.insert_job(
            con, state="queued", preset="one", n_gpus=1, slots=2, position=float(k), argv=["x"], command=f"x{k}",
            cwd=".", env={}, session=session, eta_seconds=eta, prio=prio,
        )  # fmt: skip
    return con


def test_sessions_take_turns(tmp_path):
    from gpushift import control

    # Session a queued three jobs before b and c queued one each.
    con = _queue_db(tmp_path, [("a", 600, 0), ("a", 600, 0), ("a", 600, 0), ("b", 600, 0), ("c", 600, 0)])
    order = [j["id"] for j in control.ordered_queue(con, fair=True, now=0.0)]
    assert order == [1, 4, 5, 2, 3]
    # Without fair sharing: submit order.
    assert [j["id"] for j in control.ordered_queue(con, fair=False)] == [1, 2, 3, 4, 5]


def test_priority_jobs_go_first_and_long_jobs_count_more(tmp_path):
    from gpushift import control

    con = _queue_db(tmp_path, [("a", 7200, 0), ("a", 60, 0), ("b", 60, 0), ("b", 60, 0), ("c", 60, 1)])
    order = [j["id"] for j in control.ordered_queue(con, fair=True, now=0.0)]
    # c's job was prioritized; a's first job is 2 h, so b gets two turns before a's next one.
    assert order == [5, 1, 3, 4, 2]


def test_dragging_jobs_in_the_queue(tmp_path):
    from gpushift import control, db

    con = _queue_db(tmp_path, [("a", 600, 0)] * 4)
    order = lambda: [j["id"] for j in control.ordered_queue(con)]  # noqa: E731
    assert control.move(con, 4, before=2) == "job 4 moved to before job 2"
    assert order() == [1, 4, 2, 3]
    assert db.get_job(con, 4)["prio"] == 1  # moved up: pinned like --priority
    control.move(con, 1, before=None)
    assert order() == [4, 2, 3, 1]
    assert db.get_job(con, 1)["prio"] == 0
    control.move(con, 3, before=4)
    assert order() == [3, 4, 2, 1]
    for _ in range(60):  # halving the gap again and again eventually renumbers the queue
        control.move(con, 2, before=4)
        control.move(con, 4, before=2)
    assert order() == [3, 4, 2, 1]
    assert "not queued" in control.move(con, 99, before=None)
    assert "not queued" in control.move(con, 2, before=99)


def test_a_job_moved_up_stops_behind_the_job_it_waits_for(tmp_path):
    from gpushift import control, db

    con = _queue_db(tmp_path, [("a", 600, 0)] * 4)
    db.update(con, 3, after_ids=[2])  # job 3: --after 2
    order = lambda: [j["id"] for j in control.ordered_queue(con)]  # noqa: E731
    assert "already right behind job 2" in control.move(con, 3, before=2)
    assert "already right behind job 2" in control.to_front(con, 3)
    assert "can't go ahead" in control.move(con, 2, before=None)  # the job it waits for, behind it
    assert order() == [1, 2, 3, 4]
    # Moving both, or moving them around each other in the allowed order, is fine.
    assert "moved" in control.move(con, 2, before=1)
    assert "moved" in control.move(con, 3, before=1)
    assert order() == [2, 3, 1, 4]
    assert "moved" in control.to_front(con, 2)
    # To the top, one after the other: the second lands behind the first.
    control.move(con, 4, before=2)
    control.move(con, 1, before=2)
    assert order() == [4, 1, 2, 3]
    control.to_front(con, 2)
    assert "right behind job 2" in control.move(con, 3, before=2)
    assert order() == [2, 3, 4, 1]
    assert db.get_job(con, 3)["prio"] == 1
    control.move(con, 3, before=None)
    assert "right behind job 2" in control.to_front(con, 3)
    assert order() == [2, 3, 4, 1]


def test_cpu_reading():
    import time

    from gpushift import _proc, cpustat

    s = cpustat.Sampler()
    sum(i * i for i in range(2_000_000))  # some CPU work to show up
    time.sleep(0.2)
    ballast = bytearray(300 * 2**20)  # private RAM of this process, to show up as "job 7"
    r = s.sample({os.getpid(): 7})
    assert 0 <= r["load_pct"] <= 100 and len(r["cores_pct"]) >= 1
    assert 0 < r["mem_used_mb"] <= r["mem_total_mb"]
    assert len(r["top"]) <= cpustat.TOP and all(t["pct"] > 0 and t["name"] for t in r["top"])
    mem = r["top_mem"]
    assert 0 < len(mem) <= cpustat.TOP and all(t["mb"] > 0 and t["name"] for t in mem)
    assert [t["mb"] for t in mem] == sorted((t["mb"] for t in mem), reverse=True)
    assert sum(t["mb"] for t in mem) <= r["mem_total_mb"]
    mine = _proc.tree_memory([os.getpid()])[1]
    assert mine >= len(ballast) // 2**20
    # Listed under the job's name, unless five programs hold more than this test does.
    job = next((t["mb"] for t in mem if t["name"] == "job 7"), None)
    assert job is not None or mem[-1]["mb"] >= mine * 0.8
    assert job is None or abs(job - mine) <= mine * 0.2
    assert r["disks"] and all(0 <= d["free_mb"] <= d["total_mb"] for d in r["disks"])
    assert r["io"] is None or (r["io"]["read_mb_s"] >= 0 and r["io"]["write_mb_s"] >= 0)


def test_agents_are_warned_when_a_job_succeeds_far_sooner_than_its_eta():
    from gpushift import notify

    j = {"id": 12, "tag": "sft", "state": "done", "command": "python train.py", "eta_seconds": 3600,
         "total_runtime": 14.0}  # fmt: skip
    msg = notify.for_agent([j])
    assert "Warning: it ran only 14s of its 1h00m --eta" in msg
    assert msg.count("..") == 0
    assert notify.quick_finish({**j, "total_runtime": 400.0}) is None  # over 10% of the --eta
    assert notify.quick_finish({**j, "eta_seconds": None}) is None  # nothing to compare with
    assert notify.quick_finish({**j, "state": "failed"}) is None  # failures are reported anyway


def test_jobs_that_cannot_start_say_why():
    from gpushift.scheduler import Machine, Req, never_fits

    m = Machine([0, 1], 1, 6, capacity={0: 6588, 1: 6144}, ram=2753)
    assert never_fits(Req(1, 1, 2, ram=12288), m) == "needs 12.0 GB RAM, but jobs may use only 2.7 GB in total"
    assert never_fits(Req(2, 1, 2, vram=7168, ram=1000), m) == (
        "needs 7.0 GB GPU memory, but at most 6.4 GB is free on a GPU"
    )
    assert never_fits(Req(3, 1, 2, vram=3072, ram=1000), m) is None
    assert never_fits(Req(4, 1, 2), m) is None  # unknown RAM counts as 2 GB: fits

    queue = [
        {"id": 1, "n_gpus": 1, "slots": 2, "exclusive": 0, "shared": 0, "vram_need": None, "ram_need": 12288},
        {"id": 2, "n_gpus": 1, "slots": 2, "exclusive": 0, "shared": 0, "vram_need": None, "ram_need": None,
         "waiting_for": [1]},
        {"id": 3, "n_gpus": 1, "slots": 2, "exclusive": 0, "shared": 0, "vram_need": None, "ram_need": None},
    ]  # fmt: skip
    why = cli.unplaced_reasons(queue, {}, m)
    assert why[1].startswith("needs 12.0 GB RAM") and "other programs" in why[1]
    assert why[2] == "waits for job 1, which can't start either"
    assert "no expected end" in why[3]


def test_jobs_short_of_the_same_ram_share_one_line():
    tail = "jobs may use only 3.3 GB in total (other programs use the rest)"
    why = {"5": f"needs 6.0 GB RAM, but {tail}", "3": f"needs 4.0 GB RAM, but {tail}",
           "4": f"needs 4.0 GB RAM, but {tail}", "7": "needs 7.0 GB GPU memory, but at most 6.4 GB is free on a GPU"}  # fmt: skip
    assert cli.never_lines([5, 3, 4, 7], why) == [
        "job 7 can't start: it needs 7.0 GB GPU memory, but at most 6.4 GB is free on a GPU.",
        f"3 jobs can't start until other programs free RAM: they need 4.0–6.0 GB each, but {tail}. (Jobs 3, 4, 5.)",
    ]
    assert cli.never_lines([5], why) == [f"job 5 can't start: it needs 6.0 GB RAM, but {tail}."]


class _FakeProc:
    def __init__(self, exits_after=None):
        self.polls, self.exits_after = 0, exits_after

    def poll(self):
        self.polls += 1
        return 1 if self.exits_after is not None and self.polls >= self.exits_after else None


def _fake_start(monkeypatch, proc, up_after=None):
    """Spawning returns ``proc``; the daemon is up from the ``up_after``-th probe on."""
    from gpushift import daemon

    probes = {"n": 0}

    def is_running():
        probes["n"] += 1
        return up_after is not None and probes["n"] >= up_after

    monkeypatch.setattr(daemon, "is_running", is_running)
    monkeypatch.setattr(daemon._proc, "spawn_detached", lambda argv: proc)
    monkeypatch.setattr(daemon._proc, "windowless_python", lambda: "python")
    monkeypatch.setattr(daemon.time, "sleep", lambda s: None)
    return daemon


def test_start_background_waits_for_a_slow_daemon(monkeypatch):
    # A daemon that takes many polls to come up (busy machine) counts as started.
    daemon = _fake_start(monkeypatch, _FakeProc(), up_after=200)
    assert daemon.start_background(wait=60) is True


def test_start_background_gives_up_when_the_daemon_exits(monkeypatch):
    proc = _FakeProc(exits_after=3)
    daemon = _fake_start(monkeypatch, proc)
    assert daemon.start_background(wait=60) is False
    assert proc.polls == 3  # stopped polling as soon as it exited


def _cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSHIFT_HOME", str(tmp_path))
    from gpushift.gpus import GPU

    return config.load([GPU(0, "NVIDIA GeForce GTX 1070", 8192, 0), GPU(1, "NVIDIA GeForce GTX 1060 6GB", 6144, 0)])


def test_parse_gpu_pin(tmp_path, monkeypatch):
    c = _cfg(tmp_path, monkeypatch)
    assert cli.parse_gpu_pin("0", c, "one", 1) == [0]
    assert cli.parse_gpu_pin("1070", c, "one", 1) == [0]
    assert cli.parse_gpu_pin("gtx", c, "one", 1) == [0, 1]  # every GPU whose name matches
    assert cli.parse_gpu_pin("1, 0", c, "two", 2) == [0, 1]
    assert cli.gpu_label([0], c) == "GPU 0 (GTX 1070)"
    for spec, preset, n in [
        ("5", "one", 1),
        ("3090", "one", 1),
        ("0", "cpu", 0),
        ("0", "exclusive", 2),
        ("0", "two", 2),
    ]:
        with pytest.raises(cli.CLIError):
            cli.parse_gpu_pin(spec, c, preset, n)


def test_stall_needs_a_job_far_past_its_estimate_and_quiet(tmp_path, monkeypatch):
    import time

    from gpushift import control, db, notify, paths

    monkeypatch.setenv("GPUSHIFT_HOME", str(tmp_path))
    con = db.connect()
    now = time.time()
    with db.tx(con):
        jid = db.insert_job(
            con, state="running", preset="cpu", n_gpus=0, slots=1, position=1, argv=["x"], command="x", cwd=".",
            env={}, eta_seconds=1800, started_at=now - 4 * 3600, session="s1",
        )  # fmt: skip
    log = paths.log_file(jid)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("hi\n")
    j = db.get_job(con, jid)
    assert control.stall(con, j, now) is None  # it printed just now: slow, not stuck
    os.utime(log, (now - 4 * 3600, now - 4 * 3600))  # nothing since it started
    info = control.stall(con, j, now)
    assert info and round(info["quiet_s"]) == 4 * 3600
    assert control.stall(con, j, now - 2.6 * 3600) is None  # 1.4 h in: not yet 3x its 30 min estimate
    assert "probably hung" in notify.stall_text(info, 0.0)
    assert "8x its ~30m estimate" in notify.stall_text(info, 1.0) and "may be very slow" in notify.stall_text(info, 1.0)

    # Its session hears about it once (the daemon sets stall_note).
    with db.tx(con):
        db.update(con, jid, stall_note="it is stuck")
        assert [x["id"] for x in db.take_stalled(con, "s1")] == [jid]
        assert db.take_stalled(con, "s1") == [] and db.take_stalled(con, None, jid) == []
    assert "cancel it with `gpushift cancel <id>`" in notify.stall_for_agent([db.get_job(con, jid)])


def test_daemon_flags_a_stuck_job_once(tmp_path, monkeypatch):
    import time

    from gpushift import daemon, db, paths

    monkeypatch.setenv("GPUSHIFT_HOME", str(tmp_path))
    monkeypatch.setenv("GPUSHIFT_FAKE_GPUS", "8192,6144")
    monkeypatch.setenv("GPUSHIFT_NOTIFY_LOG", str(tmp_path / "notes.txt"))
    (tmp_path / "config.toml").write_text("ui_port = 0\n")
    con = db.connect()
    now = time.time()
    with db.tx(con):
        jid = db.insert_job(
            con, state="running", preset="cpu", n_gpus=0, slots=1, position=1, argv=["x"], command="x", cwd=".",
            env={}, eta_seconds=600, started_at=now - 3 * 3600, tag="probe",
        )  # fmt: skip
    log = paths.log_file(jid)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("hi\n")
    os.utime(log, (now - 3 * 3600, now - 3 * 3600))
    d = daemon.Daemon()
    d.check_stalls()  # no CPU reading yet: wait for one
    assert db.get_job(con, jid)["stall_note"] is None
    db.set_kv(con, "job_cpu", {str(jid): 0.0})
    d.check_stalls()
    d.check_stalls()
    assert "probably hung" in db.get_job(con, jid)["stall_note"]
    notes = (tmp_path / "notes.txt").read_text().splitlines()
    assert len(notes) == 1 and notes[0].startswith("gpushift: job 1 (probe) looks stuck")


def test_jobs_follow_a_chain_of_clears(tmp_path, monkeypatch):
    from gpushift import db

    monkeypatch.setenv("GPUSHIFT_HOME", str(tmp_path))
    con = db.connect()
    with db.tx(con):
        jid = db.insert_job(
            con, state="running", preset="one", n_gpus=1, slots=1, position=1, argv=["x"], command="x", cwd=".",
            env={}, session="a",
        )  # fmt: skip
        db.remember_session(con, "a", 100, 5000.0)
        assert db.hand_over(con, "b", 100, 9000.0) == (None, [])  # pid reused by a later process: not the same
        old, jobs = db.hand_over(con, "c", 100, 5000.4)
        assert old == "a" and [j["id"] for j in jobs] == [jid]
        old, jobs = db.hand_over(con, "d", 100, 5000.0)  # cleared again
        assert old == "c" and db.get_job(con, jid)["session"] == "d"
    assert db.successor(con, "a") == "d" and db.successor(con, "c") == "d" and db.successor(con, "d") is None


def test_claude_process_is_recognised():
    from gpushift import _proc

    class P:
        def __init__(self, name, cmdline=()):
            self._n, self._c = name, list(cmdline)

        def name(self):
            return self._n

        def cmdline(self):
            return self._c

    assert _proc._is_claude(P("claude.exe")) and _proc._is_claude(P("claude"))
    assert _proc._is_claude(P("node", ["node", "/usr/lib/node_modules/@anthropic-ai/claude-code/cli.js"]))
    assert not _proc._is_claude(P("node", ["node", "server.js", "--dir", "claude-code"]))
    assert not _proc._is_claude(P("bash.exe")) and not _proc._is_claude(P("Code.exe"))


def test_failure_note_reads_utf16_output(tmp_path):
    from gpushift import runner

    log = tmp_path / "out.log"
    log.write_bytes("Docker is not running\r\n".encode("utf-16-le"))
    assert runner.failure_note(log, 1, 3) == "exit code 1 after 3s: Docker is not running"


def test_desktop_notification_drops_null_characters(tmp_path, monkeypatch):
    from gpushift import notify

    out = tmp_path / "toasts.txt"
    monkeypatch.setenv("GPUSHIFT_NOTIFY_LOG", str(out))
    notify.desktop("job 1 failed", "exit code 1 after 1s: \x00")
    assert out.read_text(encoding="utf-8") == "job 1 failed | exit code 1 after 1s: \n"


def test_cpu_temperature_prefers_the_package_sensor():
    from gpushift.cpustat import pick_cpu_temp

    lhm = [
        ("/amdcpu/0/temperature/3", "CCD1 (Tdie)", 58.0),
        ("/amdcpu/0/temperature/2", "Core (Tctl/Tdie)", 61.25),
        ("/nvidiagpu/0/temperature/0", "GPU Core", 80.0),
    ]
    assert pick_cpu_temp(lhm) == 61.2
    assert pick_cpu_temp([("coretemp", "Core 0", 50.0), ("coretemp", "Core 1", 55.0)]) == 55.0
    assert pick_cpu_temp([("nvme", "Composite", 40.0), ("acpitz", "", 27.8)]) is None


def test_heavy_work_outside_the_queue_is_reported_once(tmp_path, monkeypatch):
    import subprocess
    import sys
    import time

    from gpushift import _proc, db, hook, outside

    env = dict(os.environ, CLAUDE_CODE_SESSION_ID="s1")
    spin = [sys.executable, "-c", "while True: pass"]
    # The agent's shell waits while the program under it works; a server only waits.
    shell = [sys.executable, "-c", f"import subprocess; subprocess.run({spin!r})"]
    idle = [sys.executable, "-c", "import time; time.sleep(60)"]
    procs = [subprocess.Popen(c, env=env) for c in (shell, idle, spin)]
    procs.append(subprocess.Popen(spin, env=dict(env, GPUSHIFT_JOB_ID="7")))  # a job of another queue
    try:
        time.sleep(3)
        monkeypatch.setattr(outside, "LONG_S", 2.0)
        monkeypatch.setattr(outside, "CORES", 0.2)
        snap, scanner = _proc.Snapshot(), outside.Scanner()
        monkeypatch.setattr(outside, "LOOK_S", 0.0)
        assert scanner.scan(snap, set(), time.time()) is None  # looks at a few processes at a time
        monkeypatch.setattr(outside, "LOOK_S", 60.0)
        job = set(snap.tree(procs[2].pid))  # this one is a job of this queue
        runs = [r for r in scanner.scan(snap, job, time.time()) if r["session"] == "s1"]
        assert [r["pid"] for r in runs] == [procs[0].pid]
        assert "while True" in runs[0]["command"]
        # Scanning again must not count the same CPU time twice.
        again = [r for r in scanner.scan(snap, job, time.time()) if r["session"] == "s1"]
        assert again[0]["cores"] <= 1.3
        monkeypatch.setattr(outside, "LONG_S", 900.0)
        assert not [r for r in scanner.scan(snap, job, time.time()) if r["session"] == "s1"]  # a short run is fine
    finally:
        for p in procs:
            _proc.kill_tree(p.pid)

    monkeypatch.setenv("GPUSHIFT_HOME", str(tmp_path))
    con = db.connect()
    db.set_kv(con, "outside", [dict(runs[0], told=False)])
    assert hook.notify_session({"session_id": "other"}) is None
    assert "gpushift submit --cpu" in hook.notify_session({"session_id": "s1"})
    assert hook.notify_session({"session_id": "s1"}) is None


def test_relative_program_runs_from_the_jobs_folder(tmp_path):
    """.venv/Scripts/python.exe is found in the job's folder, not the runner's."""
    from gpushift import runner

    prog = tmp_path / "venv" / "bin" / "prog.exe"
    prog.parent.mkdir(parents=True)
    prog.write_bytes(b"")
    prog.chmod(0o755)
    job = {"argv": ["venv/bin/prog.exe", "a"], "shell": 0, "cwd": str(tmp_path)}
    args, shell = runner._popen_args(job, dict(os.environ))
    assert not shell
    assert os.path.normcase(args[0]) == os.path.normcase(str(prog))
    assert args[1:] == ["a"]
