# Changelog

## 0.1.26 (2026-12-24)

- On Windows, a job whose program is a relative path such as
  `.venv/Scripts/python.exe` no longer fails with "cannot find the file
  specified". It was looked for in the daemon's folder instead of the job's.
- `submit` says when a job looks wrong compared with earlier runs of the same
  command: `--ram` far above or below their peak, or `--eta` off by more than
  3x. It also says when a `--one` job will hold a whole GPU because its memory
  need is unknown. The text shows on `check:` lines, and in `hints` with `--json`.
- The gpu-queue skill starts with a five-point checklist for submitting.

## 0.1.25 (2026-12-24)

- `gpushift status --md` shows the status as Markdown tables, and `/queue`
  uses it, so the queue reads well in the Claude apps instead of as wrapped
  wide text. Each job shows the Claude session it came from (its name from
  `/rename` or Remote Control, else the project folder) and how long it is
  expected to take.
- A job held up by RAM now says "jobs may use only 4.9 GB in total (other
  programs use the rest)" instead of "only 4.9 GB is free for jobs", which
  read as if it would start once the running jobs ended. The status line
  reads "RAM: jobs booked 11.0 of 4.9 GB allowed".

## 0.1.24 (2026-12-11)

- A resumed conversation (`claude --continue`, `--resume`) is told which of its
  jobs are still open and to run `gpushift wait` again: the one it had in the
  background ended with the old Claude Code process, so nothing woke it up.
- Jobs survive `/clear` in a resumed conversation too. They stayed with the old
  one.

## 0.1.23 (2026-12-10)

- Jobs no longer make the machine sluggish by using all of its CPU. They run
  below normal priority, so other programs get the CPU first
  (`cpu_low_priority`), and leave a sixth of the logical CPUs alone, 2 of 12
  (`cpu_reserve`, not on macOS). Jobs already running get both when the daemon
  restarts.

## 0.1.22 (2026-12-10)

- Long or heavy CPU work belongs in the queue too. The skill now tells agents to
  submit anything over ~15 minutes or ~4 GB RAM with `--cpu`, and the hook no
  longer suggests `# no-queue` for every command without a GPU.
- Heavy work a Claude session runs outside the queue is reported once to that
  session and as a desktop notification, and listed in `gpushift status`
  (`outside` in `--json`). Nothing is stopped.
- Moving a job to the top when it waits for another queued job (`--after`) puts
  it right behind that job instead of refusing.

## 0.1.21 (2026-12-10)

- Dashboard: moving jobs in the queue is smooth. The new order shows at once
  instead of jumping back until the next refresh, and dragging near the top or
  bottom of the window scrolls the page. The ⤒ button next to the handle moves a
  job to the top, and Home and End work next to the arrow keys. Why a move was
  refused now shows at the bottom of the window, also when the page is scrolled
  down.
- An open dashboard costs the daemon far less CPU when there are many jobs: the
  check for new finished jobs, made once per listed job, uses an index.

## 0.1.20 (2026-12-09)

- A two-GPU job waiting for the shared GPU no longer gets passed forever by
  light jobs. The memory those light jobs held made the GPU look as if it would
  never be free, so the waiting job held nothing back.
- Light jobs spread out: when light jobs already share the shared GPU, the next
  one takes an idle GPU if there is one.
- A failed job whose output ends in a null byte (UTF-16 output, e.g. from
  PowerShell) no longer crashes the daemon's every tick, which stopped desktop
  notifications and flooded the log. Its failure note now reads the text.
- The dashboard's CPU card shows the CPU temperature: from the kernel's sensors
  on Linux, and on Windows from LibreHardwareMonitor while it runs.

## 0.1.19 (2026-12-02)

- Jobs on other machines. `gpushift serve --listen <address>` lets other machines
  take jobs from this one and prints the `gpushift join` command for them;
  `gpushift submit --node <name>` sends a job to one, `--node any` runs it here or
  there, whichever is free first, and `gpushift nodes` shows the machines and
  their jobs. A job handed over is an ordinary job in that machine's own queue:
  it waits behind that machine's jobs, `gpushift free` there pauses it, and its
  output, state and result come back, so `status`, `logs`, `wait` and `cancel`
  work as before. It runs in the same folder there, with that machine's
  environment. A job stays with the machine that took it: if either machine is
  away, it carries on and reports afterwards, so nothing runs twice. Messages
  are signed with a shared token but not encrypted. Agents cannot use `--node`
  or run `serve`, `join` or `token` unless the user allows it.
- `gpushift status --json` has `nodes` (the machines that joined) and
  `elsewhere` (unfinished jobs on them or waiting for one); jobs have `node`
  and `on_node`.
- README: workflows to copy, and when to use task-spooler, Slurm or Ray instead.
- `gpushift submit --ram` is rejected when it asks for more RAM than the
  machine (or the `--node` machine) has for jobs, instead of queueing a job
  that could never start. A job already queued that became too big (the
  reserve was raised) says so in `status`, without blaming other programs.
- A queued job that RAM has kept from starting for 10 minutes is reported
  once: a desktop notification, and its Claude session is told. It stays
  queued and starts by itself when RAM frees up.
- A running job that uses more RAM than it was booked for is reported the same
  way once the jobs together use more than they may book. When less than
  `ram_low_perc` (5%) of RAM is left, the newest such job that is resumable or
  `--restartable` is stopped and put back at the front of the queue, booked at
  what it really used; other jobs are never stopped. `ram_low_perc = 0` turns
  this off. `status` marks the RAM line `(overbooked)`.
- A RAM need learned from earlier runs is never more than the machine has for
  jobs, so its safety margin can't keep a job that ran here before from starting.
- Jobs are handed to another machine only when their RAM fits there; one
  submitted for a machine that can never fit it fails with the reason. A job
  without `--ram` counts as what earlier runs of the same command used, and
  is booked at that on the other machine.
- `gpushift status --json`: jobs have `ram_note`, `ram` has `max_mb`.
- Dashboard: a job with a RAM warning shows it (a line on a running job, a
  `RAM` badge with the text on a queued one). The warning is dropped once the
  job starts or RAM no longer keeps it waiting.
- Fixed: a command run at the moment the daemon first created its database
  could fail with "database is locked".
- Fixed: a join token that began with `-` could not be passed to `gpushift join --token`.

## 0.1.18 (2026-11-27)

- Dashboard: memory has its own card between CPU and storage, instead of
  sharing the CPU card.

## 0.1.17 (2026-11-27)

- Dashboard: the CPU card lists the programs using the most memory, next to the
  busiest ones, with gpushift jobs named. It counts memory only that program
  holds, the same measure jobs are booked by; an "everything else" row (other
  programs, the system, shared memory) makes the list add up to the total in
  use.
- Fixed on Windows: the busiest-programs list counted only one process of each
  program, so a program made of many processes (a browser, an editor, several
  Python jobs) showed far less CPU than it used.

## 0.1.16 (2026-11-23)

- Jobs survive `/clear`. The new conversation takes over the jobs that the one
  before it submitted, is told what they are and how far they got, and hears
  when they end. A `gpushift wait` started before the clear keeps waiting for
  them. Only the same Claude Code window takes them over; other windows and
  resumed conversations do not.

## 0.1.15 (2026-11-22)

- A running job past its estimate (with no longer earlier runs to go by) is now
  expected to need a fifth more than it has run so far, at least 5 minutes,
  instead of as long again. Jobs queued behind it get more realistic start times.

## 0.1.14 (2026-11-21)

- Dashboard: a wide queue table scrolls inside its own box instead of making
  the whole page scroll sideways.
- Jobs that can't start for lack of the same free RAM share one line on the
  dashboard and in `gpushift status` instead of one repeated line per job.

## 0.1.13 (2026-11-21)

- `gpushift submit --gpu 0` (or `--gpu 1070`, part of the name) runs a job only
  on that GPU, for timings that must be comparable. While it waits for its GPU,
  jobs that never get in its way may use the other GPUs.
- A running job far past its estimate whose log has been silent for half an
  hour is flagged as looking stuck, with whether it still uses the CPU: in
  `gpushift status`, on the dashboard, as a desktop notification, and once to
  the agent that submitted it (`gpushift wait` returns to tell it). Nothing is
  cancelled automatically.
- Dashboard: the part of a job's timeline bar past its estimate is drawn as a
  guess, and "ahead of" badges no longer list jobs whose start is unknown.
- Starting the daemon waits up to 30 s on a slow machine instead of giving up
  early, and reports at once when it exits instead.

## 0.1.12 (2026-11-19)

- A job that has run for half an hour is booked near the RAM it has used so
  far (its peak plus a margin) instead of its `--ram` or the 2 GB default, so
  generous estimates stop holding RAM that queued jobs could use.
- `gpushift status` and the dashboard say why a job can't start, e.g. "needs
  12.0 GB RAM, but only 2.7 GB is free for jobs", instead of blaming a missing
  time estimate.

## 0.1.11 (2026-11-19)

- When a job succeeds in under 10% of its `--eta`, the agent that submitted it
  is told to check its log before trusting the results: a script that skipped
  its work or stopped early also exits with 0.

## 0.1.10 (2026-11-19)

- Better runtime estimates. `--eta` is scaled by how long earlier jobs really
  ran compared with theirs (per project once it has 5 finished jobs, else over
  all projects), so start times no longer drift when estimates are padded.
  Runs that ended almost at once (under 10% of their `--eta`) don't count.
- Estimates come with a span: the middle half of what earlier runs took.
  `gpushift status` shows start times like `~44m (11:12-11:27)`, the dashboard
  shows spans for runtimes, starts and when running jobs finish, and the JSON
  has `expected_duration_range_s` and `est_start_range`. A span wider than 3x
  is left out.
- On machines with different GPUs, gpushift learns how much slower each GPU
  runs the same command and estimates a job's runtime for the GPU it runs or
  would run on. Start times and short jobs filling idle GPUs use it.

## 0.1.9 (2026-11-18)

- Agents no longer change the queue order. `--priority`, `gpushift priority`
  and `gpushift swap` are reserved for the user: the hook blocks them for
  agents, the skill tells agents not to ask for a job to be moved up, and
  `/gpushift:priority` can only be run by you.

## 0.1.8 (2026-11-18)

- Jobs only start when the RAM they need fits: gpushift learns each command's
  peak RAM from earlier runs (or takes `--ram 12G`), books it while the job
  runs, and keeps `ram_reserve_perc` (10%) of RAM free. Jobs it has not seen
  before count as 2 GB. `gpushift status` shows RAM booked. `ram_aware = false`
  turns this off.
- The default is now 3 slots per GPU (was 2), so CPU jobs no longer leave a GPU
  idle on a 2-GPU machine; RAM, not slots, now keeps the machine from
  overfilling. A `slots` value in your config still applies.

## 0.1.7 (2026-11-18)

- A `--light` job no longer waits while a `--one` job holds the shared GPU; it
  runs on an idle GPU instead.
- On Windows, freezing a job (`gpushift free`) also moves its memory out of RAM,
  so the frozen job no longer holds RAM you need. It comes back when the job
  resumes.

## 0.1.6 (2026-11-16)

- The dashboard queue shows when each job is expected to start, and marks jobs
  that start ahead of earlier ones, so it agrees with the timeline.

## 0.1.5 (2026-11-15)

- A job that runs longer than estimated no longer stops other jobs from using
  idle GPUs. Its time left is estimated from earlier runs that lasted at least
  as long, or else taken to be as long again as it has run so far.

## 0.1.4 (2026-11-15)

- AMD GPUs on Linux and Windows (not macOS). Integrated graphics with less than
  2 GB of dedicated memory are skipped.
- The hook also catches `HIP_VISIBLE_DEVICES=...` and `ROCR_VISIBLE_DEVICES=...`.

## 0.1.3 (2026-11-13)

- A job that needs more GPU memory than is free with no jobs running (because
  other programs use it) no longer blocks the jobs behind it.

## 0.1.2 (2026-11-12)

- Removed automatic free mode (freeing the GPUs while you run a game or other
  heavy GPU program). Free and resume by hand with `gpushift free` / `resume`.
- The daemon uses about a quarter of the CPU it did on Windows.

## 0.1.1 (2026-11-12)

- Agents are now woken when their jobs end, even if they were idle: `gpushift wait`
  without a job id waits for the next of the session's own jobs, and the skill tells
  agents to run it in the background after submitting.
- The dashboard is shown in the README, which is now much shorter.

## 0.1.0 (2026-11-12)

First release.

- `gpushift` CLI and scheduler daemon: presets (`--light`, `--one`, `--two`,
  `--exclusive`, `--cpu`), slots, start-time estimates learned from earlier runs,
  and `status --json` with a stable schema.
- Scheduling: first come, first served (or sessions take turns, `fair_share = true`); a waiting
  multi-GPU job can't starve, while jobs that finish in time may use idle GPUs;
  jobs with a known memory need (`--vram`, or learned from earlier runs) share GPUs;
  short jobs may run before long ones when that cuts the total waiting, without
  pushing any job back more than an hour or half its run time.
- Free mode: `gpushift free` checkpoints resumable jobs, restarts `--restartable`
  ones and freezes the rest, and says which GPU frozen jobs still hold;
  `gpushift resume` continues everything. Survives reboots and daemon restarts.
- Automatic free mode while the user runs heavy GPU programs (games, Blender, ...),
  detected from per-process GPU memory, with automatic resume afterwards.
- Notifications: the submitting Claude session is told when its jobs end, and
  desktop notifications report failures.
- `--after <job>`: a job starts only once the jobs it depends on finished
  successfully (train, then eval); it is cancelled if one of them fails.
- `gpushift ui`: a local web dashboard with the GPUs, CPU and drives, a timeline
  of what runs where and when, running jobs with their logs, the queue (drag to
  reorder) and controls. Time a job spends frozen doesn't count as run time.
- Jobs run with the submitter's cwd and environment. A command given as one
  string runs in a shell: on Windows, the Git Bash it was submitted from (what
  Claude Code's Bash tool uses) unless it uses backslash paths, otherwise
  cmd.exe; `/bin/sh` elsewhere. Missing programs or scripts and half-quoted
  commands are rejected at submit; a failed job's note includes its last output line.
- `gpushift.checkpoint`: a dependency-free helper that makes training scripts
  resumable, with examples for plain PyTorch, HF Trainer and Lightning.
- Autostart at login on Windows (HKCU Run key), Linux (systemd user service)
  and macOS (LaunchAgent).
- Claude Code plugin: the `gpu-queue` skill; `/gpushift:queue`, `/gpushift:priority`,
  `/gpushift:cancel`, `/gpushift:free` and `/gpushift:resume`; a hook that redirects
  direct GPU launches to the queue, and one that reports ended jobs.
