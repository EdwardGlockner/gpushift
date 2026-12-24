"""End-to-end tests against a real daemon (fake GPUs, real processes)."""

import json
import os
import subprocess
import sys
import time

import pytest
from conftest import PY, counter, ticker


def test_run_logs_and_env(q):
    jid = q.submit(
        "--one",
        "--",
        PY,
        "-c",
        "import os; print('cvd=' + os.environ['CUDA_VISIBLE_DEVICES'], os.environ['GPUSHIFT_JOB_ID'])",
    )
    q.wait_state(jid, "done")
    assert f"cvd=0 {jid}" in q.log(jid)
    cpu = q.submit("--cpu", "--", PY, "-c", "import os; print('cvd=[' + os.environ['CUDA_VISIBLE_DEVICES'] + ']')")
    q.wait_state(cpu, "done")
    assert "cvd=[]" in q.log(cpu)
    bad = q.submit("--cpu", "--", PY, "-c", "raise SystemExit(3)")
    q.wait_state(bad, "failed")
    assert q.job(bad)["exit_code"] == 3


def test_amd_jobs_see_only_their_gpus_under_rocm(q, monkeypatch):
    q.kill_daemon()
    monkeypatch.setitem(q.env, "GPUSHIFT_FAKE_GPU_VENDOR", "amd")
    monkeypatch.setenv("GPUSHIFT_FAKE_GPU_VENDOR", "amd")
    q.start()
    show = "import os; print('vis=' + '/'.join(os.environ.get(v, '') for v in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')))"
    if os.name == "nt":
        cases = (("--one", "vis=/0/0"), ("--two", "vis=/0,1/0,1"), ("--cpu", "vis=/-1/-1"))
    else:
        cases = (("--one", "vis=0/0/0"), ("--two", "vis=0,1/0,1/0,1"), ("--cpu", "vis=/-1/-1"))
    for preset, expected in cases:
        jid = q.submit(preset, "--", PY, "-c", show)
        q.wait_state(jid, "done")
        assert expected in q.log(jid), preset


def test_logs_have_no_blank_lines_between_output_lines(q):
    jid = q.submit("--cpu", "--", PY, "-c", "print('a'); print('b'); print('c')")
    q.wait_state(jid, "done")
    out = q.gpushift("logs", str(jid), "-n", "4").stdout
    assert "a\nb\nc\n" in out


def test_shell_string_command(q):
    jid = q.submit("--cpu", "--", "echo first && echo second")
    q.wait_state(jid, "done")
    log = q.log(jid)
    assert "first" in log and "second" in log


def test_status_json(q):
    import json

    q.submit("--one", *ticker())
    s = json.loads(q.gpushift("status", "--json").stdout)
    assert s["schema"] == 1 and s["mode"] == "normal"
    assert [g["index"] for g in s["gpus"]] == [0, 1]
    assert s["gpus"][1]["shared"] is True


def test_cancel_queued_and_running(q):
    a = q.submit("--two", *ticker())
    b = q.submit("--two", *ticker())
    q.wait_state(a, "running")
    q.wait_for(lambda: q.job(a)["pid"], what="pid")
    assert q.state(b) == "queued"
    q.gpushift("cancel", str(b))
    assert q.state(b) == "cancelled"
    q.gpushift("cancel", str(a))
    q.wait_state(a, "cancelled")


def test_priority_and_swap(q):
    blocker = q.submit("--exclusive", *ticker())
    q.wait_state(blocker, "running")
    a, b, c = (q.submit("--cpu", "--", PY, "-c", "pass") for _ in range(3))
    q.gpushift("priority", str(c))
    q.gpushift("swap", str(a), str(b))
    from gpushift import db

    assert [j["id"] for j in db.queued(q.con)] == [c, b, a]


def test_free_full_evicts_resumable_and_freezes_rest(q, tmp_path):
    q.write_config("slots = 4\n")  # the two --one jobs fill it, so `later` waits
    res = q.submit("--one", *counter(tmp_path / "c", 150))
    plain = q.submit("--one", *ticker())
    later = q.submit("--cpu", "--", PY, "-c", "print('ran')")
    for j in (res, plain):
        q.wait_state(j, "running")
    q.wait_for(lambda: q.job(res)["pid"] and q.job(plain)["pid"], what="pids")
    q.wait_resumable(res)

    out = q.gpushift("free").stdout
    assert "checkpointed and exited" in out
    assert q.state(res) == "queued" and q.job(res)["resume"] == 1
    assert q.state(plain) == "frozen"

    # frozen really means frozen: no new output
    size = len(q.log(plain))
    time.sleep(1.0)
    assert len(q.log(plain)) == size
    # queue is paused
    assert q.state(later) == "queued"

    out = q.gpushift("resume").stdout
    assert "resumed: job" in out
    q.wait_state(res, "done", timeout=40)
    log = q.log(res)
    assert "checkpointed at step" in log and "resumed at step" in log and "finished at step 150" in log
    assert q.job(res)["evictions"] == 1
    q.wait_state(later, "done", timeout=30)
    time.sleep(0.5)
    assert len(q.log(plain)) > size  # unfrozen


def test_free_soft_then_upgrade_to_full(q, tmp_path):
    res = q.submit("--one", "--resumable", *counter(tmp_path / "c", 300))
    q.wait_resumable(res)
    q.gpushift("free", "--soft")
    assert q.state(res) == "frozen"
    q.gpushift("free")  # upgrade: wakes it up so it can checkpoint
    assert q.state(res) == "queued"
    assert "checkpointed at step" in q.log(res)
    q.gpushift("resume")
    q.wait_state(res, "running", "done")


def test_double_free_and_double_resume(q):
    q.submit("--one", *ticker())
    q.gpushift("free", "--soft")
    out = q.gpushift("free", "--soft").stdout
    assert "already in free mode" in out
    q.gpushift("resume")
    assert "nothing to resume" in q.gpushift("resume").stdout


def test_submit_during_free_waits(q):
    q.gpushift("free", "--soft")
    jid = q.submit("--cpu", "--", PY, "-c", "pass")
    time.sleep(1.0)
    assert q.state(jid) == "queued"
    q.gpushift("resume")
    q.wait_state(jid, "done")


def test_job_dies_while_frozen(q):
    from gpushift import _proc

    jid = q.submit("--one", *ticker())
    q.wait_for(lambda: q.job(jid)["pid"], what="pid")
    q.gpushift("free", "--soft")
    assert q.state(jid) == "frozen"
    j = q.job(jid)
    _proc.kill_tree(j["pid"], j["pid_ctime"])
    q.wait_state(jid, "failed")
    assert "nothing to resume" not in q.gpushift("resume").stdout  # mode was free -> resumes the queue


def test_after_waits_for_a_job_and_is_cancelled_when_it_fails(q):
    import json

    # train runs until the test has looked at the queue (a fixed sleep raced a busy machine)
    gate = q.home / "train-may-finish"
    wait = f"import os, time\nwhile not os.path.exists({str(gate)!r}): time.sleep(0.1)\nprint('trained')"
    train = q.submit("--one", "--", PY, "-c", wait)
    ev = q.submit("--light", "--after", str(train), "--", PY, "-c", "print('evaluated')")
    doomed = q.submit("--cpu", "--", PY, "-c", "import time; time.sleep(2); raise SystemExit(1)")
    never = q.submit("--cpu", "--after", f"{train},{doomed}", "--", PY, "-c", "print('never')")
    q.wait_state(train, "running")
    s = json.loads(q.gpushift("status", "--json").stdout)
    assert next(j for j in s["queue"] if j["id"] == ev)["waiting_for"] == [train]
    assert q.state(ev) == "queued"  # the light GPU is free, but it waits
    q.wait_state(doomed, "failed")
    q.wait_state(never, "cancelled")
    assert f"job {doomed}" in q.job(never)["note"]
    assert q.state(ev) == "queued"
    gate.touch()
    q.wait_state(train, "done")
    q.wait_state(ev, "done")
    assert q.job(ev)["started_at"] >= q.job(train)["ended_at"]
    # Waiting for a job that already failed is refused at submit time.
    r = q.gpushift("submit", "--cpu", "--after", str(doomed), "--", PY, "-c", "pass", check=False)
    assert r.returncode != 0 and "would never run" in r.stderr
    r = q.gpushift("submit", "--cpu", "--after", "9999", "--", PY, "-c", "pass", check=False)
    assert r.returncode != 0 and "no job 9999" in r.stderr


def test_wait_without_an_id_reports_the_next_of_my_jobs(q):
    q.env["CLAUDE_CODE_SESSION_ID"] = "session-a"
    quick = q.submit("--cpu", "--", PY, "-c", "print('hi')")
    slow = q.submit("--one", *ticker())
    out = q.gpushift("wait").stdout
    assert f"job {quick}" in out and "1 more of your jobs is queued or running" in out
    assert q.job(quick)["notified"] == 1
    q.gpushift("cancel", str(slow))
    out = q.gpushift("wait").stdout
    assert f"job {slow}" in out and "cancelled" in out and "more of your" not in out
    assert "none of your jobs" in q.gpushift("wait").stdout
    # Another session's jobs are not mine.
    q.env["CLAUDE_CODE_SESSION_ID"] = "session-b"
    assert "none of your jobs" in q.gpushift("wait").stdout


def test_time_frozen_is_not_run_time(q):
    import json

    jid = q.submit("--one", *ticker())
    q.wait_for(lambda: q.job(jid)["pid"], what="pid")
    q.gpushift("free", "--soft")
    time.sleep(3)
    q.gpushift("resume")
    assert q.job(jid)["paused_s"] >= 2.5
    s = json.loads(q.gpushift("status", "--json").stdout)
    j = next(r for r in s["running"] if r["id"] == jid)
    assert j["runtime_s"] < time.time() - q.job(jid)["started_at"] - 2.5
    q.gpushift("cancel", str(jid))
    q.wait_state(jid, "cancelled")
    assert q.job(jid)["total_runtime"] < time.time() - q.job(jid)["started_at"] - 2.5


def test_eviction_timeout_falls_back_to_freeze(q):
    q.write_config("evict_timeout = 1\n")
    # claims to be resumable but never checks for the stop request (and ignores SIGTERM)
    stubborn = "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nprint('ready' + '-now', flush=True)\nwhile True: time.sleep(0.05)"
    jid = q.submit("--one", "--resumable", "--", PY, "-c", stubborn)
    q.wait_for(lambda: "ready-now" in q.log(jid), what="job started")
    q.wait_for(lambda: q.job(jid)["pid"], what="pid")
    out = q.gpushift("free").stdout
    assert "frozen instead" in out
    assert q.state(jid) == "frozen"
    q.gpushift("resume")
    assert q.state(jid) == "running"


def test_reboot_while_free(q, tmp_path):
    res = q.submit("--one", "--resumable", *counter(tmp_path / "c", 30))
    plain = q.submit("--one", *ticker())
    q.wait_for(lambda: q.job(res)["pid"] and q.job(plain)["pid"], what="pids")
    q.gpushift("free", "--soft")
    q.kill_everything()  # "reboot"
    q.start()
    q.wait_state(res, "queued")
    q.wait_state(plain, "failed")
    assert "runner lost" in q.job(plain)["note"]
    from gpushift import db

    assert db.get_mode(q.con) == "soft"  # free mode survives the restart
    time.sleep(1.0)
    assert q.state(res) == "queued"
    q.gpushift("resume")
    q.wait_state(res, "done", timeout=30)


def test_stop_leaves_running_jobs_alone(q):
    import psutil

    jid = q.submit("--one", *ticker())
    q.wait_for(lambda: q.job(jid)["pid"], what="pid")
    pid = q.job(jid)["pid"]
    q.gpushift("stop")
    time.sleep(1.0)
    assert psutil.pid_exists(pid)
    q.start()
    time.sleep(2.0)  # the new daemon adopts it instead of marking it lost
    assert q.state(jid) == "running"
    q.gpushift("cancel", str(jid))
    q.wait_state(jid, "cancelled")


def test_starvation_guard_two_gpu_job_not_starved(q):
    # Runs until the assertions below have looked (a fixed sleep raced a busy machine).
    gate = q.home / "first-may-finish"
    first = q.submit(
        "--one", "--", PY, "-c", f"import os, time\nwhile not os.path.exists({str(gate)!r}): time.sleep(0.1)"
    )
    q.wait_state(first, "running")
    big = q.submit("--two", "--", PY, "-c", "pass")
    smalls = [q.submit("--one", "--", PY, "-c", "import time; time.sleep(2)") for _ in range(3)]
    # GPU 1 is free, but the --two job at the head holds back the --one jobs.
    time.sleep(1.0)
    assert all(q.state(s) == "queued" for s in smalls)
    gate.touch()
    q.wait_state(big, "done", timeout=30)
    started_big = q.job(big)["started_at"] or q.job(big)["ended_at"]
    for s in smalls:
        q.wait_state(s, "running", "done", timeout=20)
        assert q.job(s)["started_at"] >= started_big - 0.01


def test_retry(q):
    bad = q.submit("--cpu", "--", PY, "-c", "raise SystemExit(1)")
    q.wait_state(bad, "failed")
    out = q.gpushift("retry", str(bad)).stdout
    new = int(out.split()[1])
    q.wait_state(new, "failed")
    assert q.job(new)["command"] == q.job(bad)["command"]


def _git_bash():
    from gpushift import cli

    old = os.environ.get("MSYSTEM")
    os.environ["MSYSTEM"] = "MINGW64"
    try:
        return cli.git_bash()
    finally:
        if old is None:
            del os.environ["MSYSTEM"]
        else:
            os.environ["MSYSTEM"] = old


@pytest.mark.skipif(os.name != "nt" or not _git_bash(), reason="needs Windows with Git Bash")
def test_shell_string_from_git_bash_runs_in_bash(q, tmp_path):
    # What Claude Code's Bash tool on Windows submits: /c/... paths, a
    # redirect, && and cp. cmd.exe cannot run this; the bash it came from can.
    def msys(p):
        s = str(p).replace("\\", "/")
        return f"/{s[0].lower()}{s[2:]}"

    src, dst = tmp_path / "src.txt", tmp_path / "dst.txt"
    script = tmp_path / "probe.py"
    src.write_text("hi")
    script.write_text("print('probe ran')")
    cmd = f"python {msys(script)} > {msys(tmp_path / 'probe.log')} 2>&1 && cp {msys(src)} {msys(dst)}"
    env = dict(q.env, MSYSTEM="MINGW64", PATH=os.path.dirname(PY) + os.pathsep + os.environ["PATH"])
    r = subprocess.run(
        [PY, "-m", "gpushift", "submit", "--json", "--no-start", "--cpu", "--", cmd],
        env=env,
        capture_output=True,
        text=True,
    )
    jid = json.loads(r.stdout)["id"]
    q.wait_state(jid, "done", "failed")
    assert q.state(jid) == "done", q.log(jid)
    assert (tmp_path / "probe.log").read_text().strip() == "probe ran"
    assert dst.read_text() == "hi"
    assert q.job(jid)["command"] == cmd  # shown as typed


@pytest.mark.skipif(os.name != "nt" or not _git_bash(), reason="needs Windows with Git Bash")
def test_windows_style_string_from_git_bash_runs_in_cmd(q, tmp_path):
    # Backslash paths are written for cmd.exe; bash would read them as escapes.
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "probe.py").write_text("open('ran.txt', 'w').write('yes')")
    env = dict(q.env, MSYSTEM="MINGW64", PATH=os.path.dirname(PY) + os.pathsep + os.environ["PATH"])
    r = subprocess.run(
        [PY, "-m", "gpushift", "submit", "--json", "--no-start", "--cpu", "--", r"python sub\probe.py && echo done"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    jid = json.loads(r.stdout)["id"]
    q.wait_state(jid, "done", "failed")
    assert q.state(jid) == "done", q.log(jid)
    assert (tmp_path / "ran.txt").read_text() == "yes"


def test_half_quoted_command_is_rejected_at_submit(q):
    r = q.gpushift("submit", "--cpu", "--", "python run.py exp_a 1", "mode=static", check=False)
    assert r.returncode == 2
    assert "contains spaces" in r.stderr


def test_free_restarts_restartable_job(q):
    jid = q.submit("--one", "--restartable", *ticker())
    q.wait_for(lambda: q.job(jid)["pid"], what="pid")
    out = q.gpushift("free").stdout
    assert "restarting:" in out
    assert q.state(jid) == "queued"  # stopped and back at the front, not frozen
    assert "will run again" in q.job(jid)["note"]
    q.gpushift("resume")
    q.wait_for(lambda: q.job(jid)["attempts"] == 2 and q.job(jid)["pid"], what="second run")
    assert q.state(jid) == "running"


def test_free_says_which_gpu_frozen_jobs_hold(q):
    jid = q.submit("--one", *ticker())
    q.wait_for(lambda: q.job(jid)["pid"], what="pid")
    out = q.gpushift("free").stdout
    assert "Frozen jobs keep their GPU memory:" in out
    assert "GPU 0" in out and f"gpushift cancel {jid}" in out
    q.gpushift("resume")


def test_short_job_uses_idle_gpu_while_two_gpu_job_waits(q):
    long = q.submit("--one", "--eta", "60s", *ticker(n=400))
    q.wait_state(long, "running")
    big = q.submit("--two", "--eta", "10s", "--", PY, "-c", "pass")
    short = q.submit("--one", "--eta", "5s", "--", PY, "-c", "import time; time.sleep(1)")
    slow = q.submit("--one", "--eta", "2h", "--", PY, "-c", "pass")
    q.wait_state(short, "running", "done")  # ends long before GPU 0 frees: may use GPU 1
    assert q.job(short)["gpus"] == [1]
    time.sleep(1.0)
    assert q.state(big) == "queued"
    assert q.state(slow) == "queued"  # would still be running when the --two job could start


def test_missing_script_or_program_is_rejected_at_submit(q):
    r = q.gpushift("submit", "--cpu", "--", PY, "no_such_script.py", check=False)
    assert r.returncode == 2 and "script not found" in r.stderr
    r = q.gpushift("submit", "--cpu", "--", "no-such-program-xyz", "--flag", check=False)
    assert r.returncode == 2 and "program not found" in r.stderr


def test_failure_note_shows_last_output_line(q):
    jid = q.submit("--cpu", "--", PY, "-c", "import sys; print('loading data'); sys.exit('CUDA out of memory')")
    q.wait_state(jid, "failed")
    assert "CUDA out of memory" in q.job(jid)["note"]


def _hook_notify(q, session, event="PostToolUse"):
    payload = json.dumps({"session_id": session, "hook_event_name": event, "tool_name": "Bash"})
    return subprocess.run(
        [PY, "-m", "gpushift", "hook", "notify"], input=payload, env=q.env, capture_output=True, text=True, timeout=60
    )


def test_session_is_told_when_its_job_ends(q):
    env = dict(q.env, CLAUDE_CODE_SESSION_ID="sess-a")
    r = subprocess.run(
        [PY, "-m", "gpushift", "submit", "--json", "--no-start", "--cpu", "--", PY, "-c", "raise SystemExit('boom')"],
        env=env, capture_output=True, text=True,
    )  # fmt: skip
    jid = json.loads(r.stdout)["id"]
    assert _hook_notify(q, "sess-a").stdout == ""  # still running: nothing to say
    q.wait_state(jid, "failed")
    out = json.loads(_hook_notify(q, "sess-a").stdout)["hookSpecificOutput"]
    assert out["hookEventName"] == "PostToolUse"
    assert f"job {jid}" in out["additionalContext"] and "boom" in out["additionalContext"]
    assert _hook_notify(q, "sess-a").stdout == ""  # told once
    assert _hook_notify(q, "sess-b").stdout == ""  # other sessions are not told


def _hook_clear(q, session, source="clear", claude_pid=None):
    """The SessionStart hook as Claude Code runs it after /clear, under the Claude process claude_pid."""
    payload = json.dumps({"session_id": session, "hook_event_name": "SessionStart", "source": source})
    env = dict(q.env, GPUSHIFT_CLAUDE_PID=str(claude_pid or os.getpid()))
    r = subprocess.run(
        [PY, "-m", "gpushift", "hook", "sessionstart"], input=payload, env=env, capture_output=True, text=True,
        timeout=60,
    )  # fmt: skip
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"] if r.stdout else ""


def test_jobs_follow_the_conversation_through_clear(q):
    # Session sess-a, in the Claude process that is this test, submits two jobs.
    q.env.update(CLAUDE_CODE_SESSION_ID="sess-a", GPUSHIFT_CLAUDE_PID=str(os.getpid()))
    slow = q.submit("--tag", "sft", "--one", *ticker())
    bad = q.submit("--cpu", "--", PY, "-c", "raise SystemExit('boom')")
    assert _hook_notify(q, "sess-a").stdout == ""  # the hook notes which process sess-a runs in
    q.wait_state(bad, "failed")
    q.wait_state(slow, "running")

    # /clear: sess-b in the same process gets both, the failure reported at once.
    note = _hook_clear(q, "sess-b")
    assert f"job {slow} (sft), running" in note and "still queued or running" in note
    assert f"job {bad}" in note and "boom" in note and "ended since" in note
    assert q.job(slow)["session"] == "sess-b" and q.job(bad)["notified"] == 1
    assert _hook_notify(q, "sess-b").stdout == ""  # the failure is not reported twice

    q.gpushift("cancel", str(slow))
    q.wait_state(slow, "cancelled")
    assert _hook_notify(q, "sess-a").stdout == ""  # the old conversation is gone
    out = json.loads(_hook_notify(q, "sess-b").stdout)["hookSpecificOutput"]["additionalContext"]
    assert f"job {slow} (sft) was cancelled" in out
    assert _hook_clear(q, "sess-c") == ""  # a second /clear with nothing left to hand over says nothing


def test_clear_hands_over_only_within_the_same_claude_process(q):
    q.env.update(CLAUDE_CODE_SESSION_ID="sess-a", GPUSHIFT_CLAUDE_PID=str(os.getpid()))
    jid = q.submit("--one", *ticker())
    _hook_notify(q, "sess-a")
    other = subprocess.Popen([PY, "-c", "import time; time.sleep(60)"])  # another Claude window
    try:
        assert _hook_clear(q, "sess-x", claude_pid=other.pid) == ""
    finally:
        other.kill()
    assert _hook_clear(q, "sess-y", source="resume") == ""  # only /clear hands jobs over
    assert _hook_clear(q, "sess-z", source="startup") == ""
    assert q.job(jid)["session"] == "sess-a"


def test_resumed_session_is_told_to_wait_again(q):
    q.env.update(CLAUDE_CODE_SESSION_ID="sess-a", GPUSHIFT_CLAUDE_PID=str(os.getpid()))
    slow = q.submit("--tag", "sft", "--one", *ticker())
    bad = q.submit("--cpu", "--", PY, "-c", "raise SystemExit('boom')")
    _hook_notify(q, "sess-a")
    q.wait_state(bad, "failed")
    q.wait_state(slow, "running")
    other = subprocess.Popen([PY, "-c", "import time; time.sleep(60)"])  # Claude was restarted
    try:
        note = _hook_clear(q, "sess-a", source="resume", claude_pid=other.pid)
        assert f"job {slow} (sft), running" in note and "run `gpushift wait` in the background again" in note
        assert f"job {bad}" in note and "boom" in note
        assert _hook_notify(q, "sess-a").stdout == ""  # the failure is not reported twice
        # /clear in the new process still hands the jobs over.
        assert f"job {slow} (sft)" in _hook_clear(q, "sess-b", claude_pid=other.pid)
        assert q.job(slow)["session"] == "sess-b"
        # Going back to the old conversation: a wait there is about its own jobs again.
        assert _hook_clear(q, "sess-a", source="resume", claude_pid=other.pid) == ""
        new = q.submit("--cpu", "--", PY, "-c", "pass")
        r = subprocess.run([PY, "-m", "gpushift", "wait"], env=q.env, capture_output=True, text=True, timeout=60)
        assert f"job {new}" in r.stdout
    finally:
        other.kill()


def test_wait_started_before_clear_follows_the_jobs(q):
    q.env.update(CLAUDE_CODE_SESSION_ID="sess-a", GPUSHIFT_CLAUDE_PID=str(os.getpid()))
    jid = q.submit("--one", *ticker())
    _hook_notify(q, "sess-a")
    waiter = subprocess.Popen(
        [PY, "-m", "gpushift", "wait"], env=q.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        time.sleep(1)
        assert "still queued or running" in _hook_clear(q, "sess-b")
        time.sleep(3)  # it must keep waiting, not say "none of your jobs"
        assert waiter.poll() is None
        q.gpushift("cancel", str(jid))
        out, _ = waiter.communicate(timeout=30)
    finally:
        waiter.kill()
    assert f"job {jid}" in out and "cancelled" in out
    assert q.job(jid)["notified"] == 1


def test_desktop_notification_for_failed_job(q, tmp_path):
    log = tmp_path / "toasts.txt"
    q.kill_daemon()
    q.env["GPUSHIFT_NOTIFY_LOG"] = str(log)
    q.start()
    time.sleep(0.5)
    ok = q.submit("--cpu", "--", PY, "-c", "pass")
    bad = q.submit("--cpu", "--", PY, "-c", "raise SystemExit('bad input')")
    q.wait_state(ok, "done")
    q.wait_state(bad, "failed")
    q.wait_for(lambda: log.exists() and "bad input" in log.read_text(), what="notification")
    assert f"job {ok} " not in log.read_text()  # default: failures only


def test_jobs_with_known_memory_share_a_gpu(q):
    time.sleep(1.0)  # let the daemon measure the GPUs once
    jobs = [q.submit("--one", "--vram", "3G", *ticker()) for _ in range(3)]
    for j in jobs:
        q.wait_state(j, "running")
    gpus = [q.job(j)["gpus"] for j in jobs]
    assert gpus == [[0], [0], [1]]  # 2 x 3 GB fit on the 8 GB GPU; the third goes to GPU 1


def test_memory_need_is_learned_from_earlier_runs(q):
    from gpushift import control

    cmd = ["--", PY, "-c", "import time; time.sleep(3)"]
    first = q.submit("--one", *cmd)
    q.wait_for(lambda: q.job(first)["pid"], what="pid")
    q.set_gpu_procs({q.job(first)["pid"]: 2000})
    q.wait_state(first, "done", timeout=30)
    assert q.job(first)["peak_vram_mb"] == 2000
    second = q.submit("--one", *cmd)
    need = control.vram_need(q.con, q.job(second))
    assert need == int(2000 * control.PACK_MARGIN + control.PACK_EXTRA_MB)


def test_jobs_wait_for_ram(q):
    # 10 GB of RAM, none of it in use, no reserve: a second 6 GB job waits
    # for the first even though GPU 1 is free.
    q.kill_daemon()
    q.env["GPUSHIFT_FAKE_RAM"] = "10000,0"
    q.write_config("ram_reserve_perc = 0\n")
    q.start()
    first = q.submit("--one", "--ram", "6G", *ticker(40))
    second = q.submit("--one", "--ram", "6G", *ticker(40))
    q.wait_state(first, "running")
    time.sleep(1.5)
    assert q.state(second) == "queued"
    s = json.loads(q.gpushift("status", "--json").stdout)
    assert s["ram"]["booked_mb"] >= 6144 and s["ram"]["budget_mb"] <= 10000
    q.wait_state(second, "running", timeout=30)  # once the first is done


def test_ram_peak_is_recorded(q):
    big = "x = bytearray(200 * 2**20); import time; time.sleep(3)"
    jid = q.submit("--cpu", "--", PY, "-c", big)
    q.wait_state(jid, "done", timeout=30)
    assert q.job(jid)["peak_ram_mb"] >= 200


@pytest.mark.skipif(
    sys.platform == "darwin", reason="macOS does not report shared memory: mapped files count as private"
)
def test_memory_mapped_files_are_not_booked(q, tmp_path):
    # Reading a 300 MB file through mmap fills the working set, but the OS can
    # drop those pages any time: they are not RAM the job needs.
    data = tmp_path / "data.bin"
    data.write_bytes(os.urandom(300 * 2**20))
    script = (
        f"import mmap, time\nf = open({str(data)!r}, 'rb')\nm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)\n"
        "s = sum(m[i] for i in range(0, len(m), 4096))\ntime.sleep(3)\n"
    )
    jid = q.submit("--cpu", "--", PY, "-c", script)
    q.wait_state(jid, "done", timeout=60)
    assert 0 < q.job(jid)["peak_ram_mb"] < 150


@pytest.mark.skipif(sys.platform == "darwin" or (os.cpu_count() or 1) < 4, reason="needs CPU affinity and 4 CPUs")
def test_jobs_leave_cpu_for_the_desktop(q):
    import psutil

    n = os.cpu_count()
    if len(psutil.Process().cpu_affinity()) != n:
        pytest.skip("the tests themselves may not use every CPU")
    low = psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10
    q.kill_daemon()
    q.write_config("cpu_reserve = 1\n")
    q.start()
    # The limits must reach what the job starts, from its first moment on.
    child = "import os, psutil; p = psutil.Process(); print('cpu', int(p.nice()), len(p.cpu_affinity()))"
    script = f"import subprocess, sys, time; subprocess.run([sys.executable, '-c', {child!r}]); time.sleep(30)"
    jid = q.submit("--cpu", "--", PY, "-c", script)
    q.wait_state(jid, "running")
    end = time.time() + 20
    while (want := f"cpu {int(low)} {n - 1}") not in (log := q.gpushift("logs", str(jid)).stdout):
        assert time.time() < end, f"no {want!r} in: {log}"
        time.sleep(0.2)
    # A config change reaches jobs that already run.
    job = psutil.Process(q.job(jid)["pid"])
    q.write_config("cpu_reserve = 2\n")
    end = time.time() + 20
    while len(job.cpu_affinity()) != n - 2 and time.time() < end:
        time.sleep(0.2)
    assert job.cpu_affinity() == list(range(2, n))
    q.gpushift("cancel", str(jid))


def test_dashboard(q, tmp_path):
    import socket
    import urllib.error
    import urllib.request

    with socket.socket() as s:  # a free port
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    q.write_config(f"ui_port = {port}\n")
    q.kill_daemon()
    q.start()
    base = f"http://127.0.0.1:{port}"
    jid = q.submit("--one", *ticker())
    q.wait_state(jid, "running")

    def get(path):
        q.wait_for(lambda: _reachable(base), 10, "dashboard")
        return urllib.request.urlopen(base + path, timeout=10).read()

    assert b"<title>gpushift</title>" in get("/")
    s = json.loads(get("/api/status"))
    assert [j["id"] for j in s["running"]] == [jid]

    def post(path, headers):
        req = urllib.request.Request(base + path, data=b"{}", headers=headers, method="POST")
        try:
            return urllib.request.urlopen(req, timeout=10).status
        except urllib.error.HTTPError as e:
            return e.code

    assert post(f"/api/cancel/{jid}", {}) == 403  # no X-Gpushift header: refused
    assert q.state(jid) == "running"
    assert post(f"/api/cancel/{jid}", {"X-Gpushift": "1"}) == 200
    q.wait_state(jid, "cancelled")


def _reachable(base):
    import urllib.request

    try:
        urllib.request.urlopen(base + "/api/status", timeout=2)
        return True
    except OSError:
        return False


def test_short_whole_machine_job_runs_before_a_long_one_gpu_job(q):
    q.gpushift("free")  # queue both before the daemon decides
    long = q.submit("--one", "--eta", "4h", *ticker())
    short = q.submit("--exclusive", "--eta", "1m", *ticker(20))
    q.gpushift("resume")
    q.wait_state(short, "running")
    assert q.state(long) == "queued"
    q.wait_state(short, "done")
    q.wait_state(long, "running")
    q.gpushift("cancel", str(long))
    from gpushift import paths

    assert f"job {short} runs ahead of job {long}" in paths.daemon_log().read_text()


def test_status_shows_the_span_of_runtimes_and_starts(q):
    import datetime as dt

    from gpushift import db

    con = q.con
    for r in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 0.01):  # the near-instant run (0.01) is left out
        db.insert_job(
            con, state="done", preset="one", n_gpus=1, slots=2, position=0.0, argv=["x"], command="x", cwd=".",
            env={}, project="elsewhere", eta_seconds=1000, total_runtime=1000 * r, ended_at=1.0,
        )  # fmt: skip
    # two run on the two GPUs, the third waits for one of them
    ids = [q.submit("--one", "--eta", "1h", "--", PY, "-c", "import time; time.sleep(60)") for _ in range(3)]
    q.wait_state(ids[0], "running")
    q.wait_state(ids[1], "running")
    s = json.loads(q.gpushift("status", "--json").stdout)
    third = next(j for j in s["queue"] if j["id"] == ids[2])
    assert third["expected_duration_s"] == 2700  # 1 h x the median 0.75
    assert third["expected_duration_range_s"] == [2250, 3150]  # x 0.625 and 0.875
    lo, hi = (dt.datetime.strptime(t, "%Y-%m-%dT%H:%M:%S%z").timestamp() for t in third["est_start_range"])
    assert abs((hi - lo) - 900) < 90  # it waits for the first two: their span
    out = q.gpushift("status").stdout
    assert "-" in next(line for line in out.splitlines() if f" {ids[2]} " in line)


def test_a_job_submitted_with_gpu_runs_only_there(q):
    # GPU 0 is idle, but the job asked for GPU 1.
    jid = q.submit("--one", "--gpu", "1", *ticker(20))
    q.wait_state(jid, "running", "done")
    assert q.job(jid)["gpus"] == [1] and q.job(jid)["only_gpus"] == [1]
    s = json.loads(q.gpushift("status", "--json").stdout)
    assert next(j for j in s["running"] + s["recent"] if j["id"] == jid)["only_gpus"] == [1]


def _fake_ram(q, tmp_path, total: int, used: int, **env):
    """Give the daemon a RAM reading the test can change while it runs."""
    f = tmp_path / "ram.txt"
    tmp = tmp_path / "ram.tmp"
    tmp.write_text(f"{total},{used}")
    os.replace(tmp, f)
    if q.env.get("GPUSHIFT_FAKE_RAM") != str(f):
        q.kill_daemon()
        q.env.update(GPUSHIFT_FAKE_RAM=str(f), GPUSHIFT_NOTIFY_LOG=str(tmp_path / "toasts.txt"), **env)
        q.start()
        time.sleep(0.8)  # one reading


def test_a_job_asking_for_more_ram_than_the_machine_has_is_rejected_at_submit(q):
    r = q.gpushift("submit", "--no-start", "--cpu", "--ram", "100G", "--", PY, "-c", "pass", check=False)
    assert r.returncode != 0 and "could never start" in r.stdout + r.stderr and "57.6 GB" in r.stdout + r.stderr
    assert q.con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0
    q.submit("--cpu", "--ram", "50G", "--", PY, "-c", "pass")  # under the 57.6 GB jobs may book


def test_a_queued_job_that_became_too_big_is_reported_at_once(q):
    q.gpushift("free")  # keep it queued
    jid = q.submit("--cpu", "--ram", "50G", "--", PY, "-c", "pass")
    q.write_config("ram_reserve_perc = 50\n")  # now jobs may book 32 GB at most
    q.gpushift("resume")
    q.wait_for(lambda: q.job(jid)["ram_note"], what="RAM warning")
    assert "can never start here" in q.job(jid)["ram_note"] and q.state(jid) == "queued"
    out = q.gpushift("status").stdout
    assert f"job {jid} can't start: it needs 50.0 GB RAM, more than the 32.0 GB this machine has for jobs." in out
    assert "other programs" not in out


def test_session_is_told_when_ram_keeps_its_job_from_starting(q, tmp_path):
    # 10 GB of RAM, 9.5 GB of it used by other programs: nothing is left for jobs.
    _fake_ram(q, tmp_path, 10000, 9500, GPUSHIFT_RAM_WAIT="1")
    env = dict(q.env, CLAUDE_CODE_SESSION_ID="sess-a")
    r = subprocess.run(
        [PY, "-m", "gpushift", "submit", "--json", "--no-start", "--cpu", "--ram", "2G", "--", PY, "-c", "pass"],
        env=env, capture_output=True, text=True,
    )  # fmt: skip
    jid = json.loads(r.stdout)["id"]
    q.wait_for(lambda: q.job(jid)["ram_note"], what="RAM warning")
    assert q.state(jid) == "queued"  # it is never cancelled
    said = json.loads(_hook_notify(q, "sess-a").stdout)["hookSpecificOutput"]["additionalContext"]
    assert f"job {jid}" in said and "needs 2.0 GB RAM, but jobs may use only 0.0 GB in total" in said
    assert _hook_notify(q, "sess-a").stdout == ""  # told once
    toasts = (tmp_path / "toasts.txt").read_text()
    assert f"job {jid}" in toasts and "can't start" in toasts
    _fake_ram(q, tmp_path, 10000, 0)  # the other programs are gone
    q.wait_state(jid, "done", timeout=30)
    assert q.job(jid)["ram_note"] is None  # it started: the warning is over


def test_ram_running_out_requeues_the_newest_job_that_can_be_stopped_safely(q, tmp_path):
    _fake_ram(q, tmp_path, 10000, 0)
    # Both use far more than the 1 MB they asked for.
    plain = q.submit("--cpu", "--ram", "1M", *ticker())
    res = q.submit("--cpu", "--ram", "1M", *counter(tmp_path / "c", 100))
    for j in (plain, res):
        q.wait_state(j, "running")
    q.wait_resumable(res)
    q.wait_for(lambda: len(q.con.execute("SELECT value FROM kv WHERE key='job_ram'").fetchone()[0]) > 8, what="RAM use")
    time.sleep(1.5)
    assert q.state(res) == "running" and q.job(res)["ram_note"] is None  # plenty of RAM left: nobody minds

    _fake_ram(q, tmp_path, 10000, 9800)  # 2% left
    q.wait_for(lambda: q.job(res)["evictions"] == 1 and q.state(res) == "queued", what="job requeued")
    j = q.job(res)
    assert "running out of RAM" in j["note"] and "resume from checkpoint" in j["note"]
    assert "stopped and put back" in j["ram_note"] and j["resume"] == 1
    assert j["ram_mb"] >= j["peak_ram_mb"] > 1  # booked at what it really used
    time.sleep(1.5)
    # the job that can't be stopped safely is left alone, with a warning; the other waits for RAM
    assert q.state(plain) == "running" and "more than the 0.0 GB it was booked for" in q.job(plain)["ram_note"]
    assert q.state(res) == "queued"
    toasts = (tmp_path / "toasts.txt").read_text()
    assert f"job {res}" in toasts and "RAM ran low" in toasts

    _fake_ram(q, tmp_path, 10000, 0)
    q.wait_state(res, "done", timeout=40)
    log = q.log(res)
    assert "checkpointed at step" in log and "resumed at step" in log and "finished at step 100" in log


def test_submit_flags_ram_eta_and_vram_far_from_earlier_runs(q):
    from gpushift import db

    job = ["--", PY, "-c", "print('hi')"]
    first = q.submit("--one", *job)
    q.wait_state(first, "done")
    with db.tx(q.con) as con:
        db.update(con, first, peak_ram_mb=1000, peak_vram_mb=500, total_runtime=60)

    r = json.loads(q.gpushift("submit", "--json", "--no-start", "--one", "--ram", "8G", "--eta", "2h", *job).stdout)
    hints = " ".join(r["hints"])
    assert "--ram 8.0 GB is 8x" in hints and "earlier runs of this command took about 1m" in hints
    assert "--vram" not in hints  # learned from the earlier run: it can share a GPU already

    out = q.gpushift("submit", "--no-start", "--one", "--ram", "500M", "--", PY, "-c", "print('new')").stdout
    assert "check: it holds a whole GPU" in out and "--ram" not in out  # no earlier runs to compare --ram with

    r = json.loads(q.gpushift("submit", "--json", "--no-start", "--one", "--ram", "500M", *job).stdout)
    assert any("less than the 1.0 GB" in h for h in r["hints"])
