# gpushift

[![ci](https://github.com/EdwardGlockner/gpushift/actions/workflows/ci.yml/badge.svg)](https://github.com/EdwardGlockner/gpushift/actions/workflows/ci.yml)
[![pypi](https://img.shields.io/pypi/v/gpushift)](https://pypi.org/project/gpushift/)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![platforms](https://img.shields.io/badge/platforms-linux%20%7C%20windows%20%7C%20macos-lightgrey)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Share one GPU machine between your Claude Code agents and yourself. Agents queue
their GPU work instead of launching it, so they never crash each other's runs, and
the queue steps aside whenever you need the GPUs yourself.

- **One queue for every session.** A Claude Code hook stops agents that launch
  training directly and tells them how to queue it.
- **The machine is still yours.** Free the GPUs with one command: running jobs save
  a checkpoint and step aside, and carry on when you resume.
- **No idle GPUs.** Jobs run in the order they were queued, but short jobs may fill
  a GPU that would otherwise sit idle, and small jobs share a GPU.
- **You stay informed.** Agents hear when their jobs end, you get a desktop
  notification when one fails, and a local dashboard shows everything.
- Windows, Linux and macOS, any number of NVIDIA GPUs, and AMD GPUs on Linux and
  Windows. No configuration needed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/EdwardGlockner/gpushift/main/docs/img/gpushift-dark.svg">
  <img alt="Claude sessions submit GPU jobs to one shared queue, which runs one job per GPU. A hook blocks direct launches. /gpushift:free makes jobs checkpoint and step aside, and /gpushift:resume continues them." src="https://raw.githubusercontent.com/EdwardGlockner/gpushift/main/docs/img/gpushift-light.svg">
</picture>

## Quickstart

```bash
uv tool install gpushift   # or: pipx install gpushift
gpushift init              # detects your GPUs and starts gpushift (also at login)
```

Then, in Claude Code:

```text
/plugin marketplace add EdwardGlockner/gpushift
/plugin install gpushift@gpushift
```

That's it: agents now queue their GPU work. You can queue jobs too:

```text
$ gpushift submit --one --eta 40m -- python train.py
job 14 queued (one: 1 GPU, 2 slots) tag=resnet
position 2 of 3, estimated start: ~40m (14:52)
```

## Dashboard

`gpushift ui` opens a live dashboard in your browser: what runs on each GPU, CPU and
disk usage, a timeline of what runs when, the queue (drag jobs to reorder them) and
each job's output. `gpushift status` shows the same in the terminal.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/EdwardGlockner/gpushift/main/docs/img/gpushift-dashboard-dark.png">
  <img alt="The gpushift dashboard: two GPU cards with their load, memory, temperature and running job; CPU and storage cards; a timeline of running and queued jobs per GPU; and the queue." src="https://raw.githubusercontent.com/EdwardGlockner/gpushift/main/docs/img/gpushift-dashboard-light.png">
</picture>

## Submitting jobs

Pick how much of the machine a job needs:

| Preset | For | Gets |
|---|---|---|
| `--light` | Small evals and inference | Shares one GPU with other light jobs, or takes an idle GPU when that one is busy |
| `--one` (default) | Most jobs | One GPU |
| `--two` | Multi-GPU training | All GPUs |
| `--exclusive` | Benchmarks | The whole machine |
| `--cpu` | Preprocessing | No GPU |

Useful options:

- `--eta 40m`: how long the job takes, for better start times. gpushift scales it
  by how long earlier jobs of the project really ran compared with their `--eta`,
  and shows start times as a span (`~44m (11:12-11:27)`).
  Without it, gpushift learns from earlier runs of the same command, and from how
  much faster each GPU ran them.
- `--after 12`: start only once job 12 has succeeded, e.g. an eval after its
  training run. Use this whenever order matters; otherwise jobs may run side by side.
- `--restartable`: the job is safe to stop and run again from the start.
- `--gpu 0` (or `--gpu 1070`, part of the GPU's name): run only on that GPU, for
  timings you want to compare between runs. The job waits for that GPU even
  when another one is idle.

A running job that has taken over 3x its estimate (and at least an hour more)
and printed nothing for half an hour is flagged as looking stuck: in `gpushift
status`, on the dashboard, in a desktop notification and to the agent that
submitted it, along with whether it still uses the CPU. gpushift never cancels it.

Jobs run in the folder and environment you submitted them from (including your
virtualenv), on the GPUs gpushift picked for them. See `gpushift submit --help` for
everything else.

On AMD GPUs, jobs get their GPUs through `ROCR_VISIBLE_DEVICES` (Linux) or
`HIP_VISIBLE_DEVICES` (Windows). No ROCm tools are needed. If NVIDIA GPUs are
present too, only those are used. Integrated AMD graphics with less than 2 GB of
dedicated memory are skipped. AMD GPUs on macOS are not supported (ROCm doesn't
run there).

## When you need the GPUs

```bash
gpushift free      # pause the queue and clear the GPUs
gpushift resume    # carry on
```

Jobs that can save a checkpoint do so and resume later, restartable jobs start over
later, and other jobs are paused in place (they keep their GPU memory). Only you can
free or resume; agents can't.

## Making jobs resumable

So that freeing the GPUs doesn't cost progress, let your training loop check whether
gpushift wants it to stop, and save a checkpoint when it does:

```python
from gpushift import checkpoint as ckpt

last = ckpt.latest_checkpoint("checkpoints", "step*.pt")  # None on a fresh start
step = load(last) if last else 0
while step < total:
    train_step()
    step += 1
    if ckpt.should_stop():
        with ckpt.atomic_path(f"checkpoints/step{step:08d}.pt") as tmp:
            torch.save(state, tmp)
        break  # gpushift requeues the job and resumes it later
```

It has no dependencies and works in any environment. Examples for
[PyTorch](examples/pytorch_resumable.py), [HF Trainer](examples/hf_trainer_resumable.py)
and [Lightning](examples/lightning_resumable.py).

## Claude Code plugin

![An agent runs python train_lora.py; the gpushift hook blocks it and the agent submits it to the queue instead](https://raw.githubusercontent.com/EdwardGlockner/gpushift/main/docs/img/gpushift-hook.gif)

- **A skill** that teaches agents to queue GPU work and pick sensible options.
- **A hook** that blocks direct GPU launches (`python train.py`, `torchrun`,
  `accelerate launch`, ...) and shows the agent how to queue them instead. Add
  `# no-queue` to a command to let it through.
- **Wake-ups**: agents run `gpushift wait` in the background, so a session hears
  when its jobs end, even if it was idle. After `/clear`, the new conversation
  takes over the jobs of the one before and hears about them too. A resumed
  conversation is reminded to wait again, since its wait ended with Claude Code.
- **Commands**: `/gpushift:queue`, `/gpushift:priority`, `/gpushift:cancel`,
  `/gpushift:free` and `/gpushift:resume`.

Not using the plugin? Add this to your `CLAUDE.md`:

> Never launch GPU jobs directly; submit them with `gpushift submit` (`gpushift submit --help`, `gpushift status`).

## Workflows

**Several agents on one machine.** Nothing to do beyond the Quickstart: each Claude
Code session submits its own jobs and is woken when they end. To see who is waiting
for what, and to let sessions take turns:

```bash
gpushift status                 # or: gpushift ui
gpushift config --edit          # fair_share = true
```

**Train, then evaluate.** `--after` holds the eval until training has succeeded, and
cancels it if training fails:

```text
$ gpushift submit --one --eta 3h --tag lora -- python train.py --out runs/lora
job 21 queued ...
$ gpushift submit --light --after 21 --tag lora-eval -- python eval.py runs/lora
```

**A sweep that never gets in your way.** Queue the runs as `--restartable` (or make
them resumable, above): `gpushift free` clears them off the GPUs when you need the
machine, and `gpushift resume` puts them back.

```bash
for lr in 1e-4 3e-4 1e-3; do
  gpushift submit --one --restartable --tag "sweep-lr$lr" -- python train.py --lr $lr
done
```

**Small jobs side by side.** Jobs that say how much GPU memory they need share a GPU
when they fit; gpushift learns the need from earlier runs of the same command.

```bash
gpushift submit --light --vram 2G -- python embed.py shard-0
gpushift submit --light --vram 2G -- python embed.py shard-1
```

**A timing you can trust.** `--exclusive` runs a benchmark with nothing else on the
machine. `--gpu` pins a job to one card, so runs are comparable while the other
card stays in use:

```bash
gpushift submit --exclusive -- python bench.py
gpushift submit --one --gpu 0 -- python bench.py
```

## More than one machine

A second machine can run jobs for the one you work on, e.g. a desktop with a big GPU
for your laptop. Both need gpushift installed (`gpushift init`).

On the machine you submit from, with an address other machines reach it at:

```text
$ gpushift serve --listen 100.64.0.5
listening for other machines on 100.64.0.5:8238
On each machine that should run jobs for this one:
  gpushift join http://100.64.0.5:8238 --token Jq3...
```

Run that `gpushift join` command on the other machine. Then:

```bash
gpushift nodes                                        # who joined, and what runs there
gpushift submit --node desktop --one -- uv run train.py
gpushift submit --node any --one -- uv run train.py   # here or there, whichever is free first
```

`gpushift status`, `logs`, `wait` and `cancel` work as for any other job: the output
comes back as the job runs. What to know:

- **Same folder, its own environment.** The job runs in the folder you submitted it
  from, which must exist on the other machine too (a shared drive, or the same
  checkout at the same path). Your shell's environment is not sent, so start the
  job with something that finds its own, such as `uv run`.
- **The other machine stays its owner's.** Your jobs wait behind its own, and
  `gpushift free` there pauses them like any other job; nothing new is sent to it
  until `gpushift resume`.
- **Nothing runs twice.** A job stays with the machine that took it. If either
  machine sleeps or drops off the network, the job carries on and reports when they
  see each other again. `gpushift nodes --forget <name>` gives up on a machine
  that is gone for good.
- **Use a network you trust.** A joined machine runs the commands it is sent. Messages
  are signed with the token, so nobody without it can send or change them, but
  they are not encrypted: use Tailscale, WireGuard, an SSH tunnel or your own LAN.
  `gpushift token --new` locks out machines that joined with the old token.
- Jobs go elsewhere only when you say so with `--node` (or `[nodes] default` in the
  config). Agents cannot use `--node` unless you allow it there.

## Commands

| Command | |
|---|---|
| `gpushift submit [preset] -- <cmd>` | Queue a job |
| `gpushift status` / `gpushift ui` | See what's running and waiting |
| `gpushift logs <id> -f` | Follow a job's output |
| `gpushift wait [<id>]` | Wait for a job (or the next of your jobs) to end |
| `gpushift cancel <id>` / `gpushift retry <id>` | Cancel a job / run it again |
| `gpushift priority <id>` | Move a job to the front |
| `gpushift free` / `gpushift resume` | Free the GPUs / carry on |
| `gpushift serve` / `gpushift join` / `gpushift nodes` | Let other machines run jobs / run jobs for another / see them |
| `gpushift config --edit` | Change settings |

`gpushift --help` lists the rest.

## Configuration

Nothing needs configuring. To change something, run `gpushift config --edit`: the
file explains every setting, such as which GPUs to use, the dashboard port, and whether Claude sessions take turns instead of first come,
first served.

## Is gpushift the right tool?

| Use | When |
|---|---|
| **gpushift** | One workstation that you and your coding agents share. It must step aside when you need it, run on Windows, macOS or Linux, and need no setup. |
| task-spooler | A plain command queue on one Unix machine is enough: nobody uses the desktop, and no agent needs to be kept from launching jobs directly. |
| Slurm | Many people share many machines, with accounts, partitions and admins to run the cluster. |
| Ray | The program itself has to spread over several machines (distributed training, tuning, serving). |

## How it works

A small background service per user keeps the queue in a local SQLite database and
starts each job when its GPUs are free. It recovers after crashes and reboots, and
the queue keeps its place even while the service is stopped. Its state lives in
`%LOCALAPPDATA%\gpushift` (Windows), `~/.local/state/gpushift` (Linux) or
`~/Library/Application Support/gpushift` (macOS).

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

The tests run a real queue on fake GPUs, so they don't need a GPU.
