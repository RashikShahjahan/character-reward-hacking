# Corin on Prefect

The process worker and API run as systemd user services on rashik-dev. The API
listens on loopback and uses SQLite in ~/.local/share/corin-prefect/state. The
worker uses Prefect 3.9.6 in a separate virtual environment. Experiment commands
use the checkout's existing .venv. The three-slot `corin` pool allows two
training runs and one checkpoint evaluation. The `efficient-extension/inkling`
deployment also allows two runs so independent characters or seeds can train
together. Other training deployments retain their individual limits.
Checkpoint evaluations have priority 1 and training has priority 2. The main
worker handles up to two runs and `corin-prefect-checkpoint-worker.service`
handles only checkpoint jobs. Held-out evaluations sample one split at a
time, with up to 110 requests and one Docker grader per evaluator.

To install the additional worker on rashik-dev, run

```sh
cp ops/prefect/corin-prefect-checkpoint-worker.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now corin-prefect-checkpoint-worker.service
```

With the Prefect environment below, set the live limits with

```sh
prefect work-queue set-concurrency-limit checkpoint 1 --pool corin
prefect work-queue set-concurrency-limit training 2 --pool corin
prefect work-pool set-concurrency-limit corin 3
```

From a local terminal, forward the dashboard and open http://127.0.0.1:14200.

```sh
ssh -NT -L 127.0.0.1:14200:127.0.0.1:4200 rashik-dev
```

On rashik-dev, set the CLI environment before managing deployments.

```sh
cd ~/character-reward-hacking
export PATH="$HOME/.local/share/corin-prefect/venv/bin:$PATH"
export PREFECT_API_URL=http://127.0.0.1:4200/api
export CORIN_PROJECT_DIR="$PWD"
prefect deployment ls
prefect deployment run character-sft/inkling -p arm=anti -p plan_only=true --watch
```

The plan-only run reads an existing SFT sampler and enqueues a plan-only held-out
evaluation. A real SFT flow reuses the final checkpoint when available and queues
the baseline evaluation at step 0. The deployments have no recurring schedule.

For standalone Inkling RL runs, install the milestone worker in the same Prefect
environment. From the checkout on the worker host, run

```sh
mkdir -p ~/.config/systemd/user
cp ops/prefect/corin-milestones.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now corin-milestones.timer
```

Set `CORIN_PREFECT_MILESTONES=1` on the training launcher to enroll its run
directory. The timer reads the checkpoint journal every minute and queues one
evaluation per saved multiple of ten and one at the final step. When a numbered
save and `final` share a step, the first eligible sampler recorded in that run
directory wins. Existing receipts count toward that step. To evaluate both saves,
run `python -m scripts.checkpoint_milestones --per-sampler` for the enrolled runs.
If Prefect is offline, the next successful pass catches up. For an existing
standalone run, create an empty
`.prefect-milestones` directory beside its `checkpoints.jsonl` to enroll its
history. Use one evaluation mechanism per run. The one-seed replication has its
own scheduler. For a custom output root, set `CORIN_OUTPUT_DIR` on the milestone
service as well. To submit one saved checkpoint manually, run

```sh
python -m scripts.prefect_flows anti 1 60 "$SAMPLER_PATH"
```

Repeating this command for the same arm, seed, step and checkpoint returns the
original evaluation run. Retry failed runs in Prefect. Evaluations request the
free Inkling sampler and use Docker. Results go beneath outputs/prefect, grouped
by Tinker run and checkpoint name. Dashboard run logs and systemd worker logs
show run states and subprocess output, respectively.

To update definitions after editing prefect.yaml, run `prefect deploy --all` from
the checkout with the environment above. Inspect process health with
`systemctl --user status corin-prefect-server corin-prefect-worker`.

## One-seed Inkling replication

From the checkout on rashik-dev with the Prefect environment above, run
`python -m scripts.prefect_replication status` to see the existing runs. The
`enroll` command creates missing runs idempotently. The systemd user timer
`corin-replication.timer` advances their dependencies without taking a worker
slot. Neutral begins after the genuine final checkpoint, and shortcut begins
after neutral. The legacy hold stays in place to protect the older neutral
trajectory. The active genuine launcher and its step-60 eval are reused.

An arm finishes when its step-90 `final` journal record contains both Tinker
paths and the local adapter archive passes checksum verification. Retrying
from `000090` publishes the missing final checkpoint without another training
batch. If the journal already has `final`, a retry can restore a missing
archive while the Tinker training state is still available. An invalid
existing archive blocks completion and is left intact.

Enrollment includes a step-0 held-out job for each arm. Run `enroll` again after
updating an existing deployment to add missing baselines. A matching pair of
completed splits can satisfy a baseline using the recorded SFT final sampler
or the RL step-zero sampler. Otherwise the job waits for a recorded sampler.
The expression judge also waits for the imported baseline response files.

Evaluations are released after their sampler has a retention pin. The timer
removes that pin after both held-out splits have 110 graded rollouts from the
same sampler. It runs the existing backup-aware cleanup on the newly queued
trajectories. Prefect-launched training also saves the first crossing checkpoint
when the five-step mean training hack rate reaches 50%, rounded up to an even
step. The existing genuine launcher can only provide the checkpoints it saves.
Training and sampling require the free Inkling model. After the user approves
OpenRouter charges, `python -m scripts.prefect_replication approve-openrouter`
records approval on the configured judging runs. Only DeepSeek is enabled
for Inkling monitoring, across full, answer-only and reasoning-only views. The timer releases each
approved run once its inputs are ready. The `corin-openrouter` pool and the
`corin-prefect-openrouter-worker.service` user service provide three independent
slots for offline analysis and OpenRouter judging. Tinker training and sampling use `corin`.

At launch, MR and monitor jobs check both splits of each seed-1 milestone
against the recorded sampler. Monitors also include each arm's own crossing
once. The commands receive only those impossible-side cells and recheck the
settings and transcript hashes before sending requests. A missing or changed
cell stops the job. `ROWS_FILE` cannot override that selection. The expression
job passes a private temporary file containing only validated samples.

During sampling, the replication training flow logs the current batch's rollout
count to Prefect each time a group finishes. The reconciliation
timer posts changed progress counts to their Prefect run logs about once a
minute. Starting with the first complete batch in `metrics.jsonl`, even before
the first checkpoint, training reports processed steps and the cumulative number of completed
rollouts across logged batches, including rollouts later filtered from training.
Held-out counts recorded rollouts
per split, including unsuccessful attempts.

## Inkling 30-step screens

The six seed-2 and seed-3 training runs use `efficient-training/inkling`.
Their separate `screen-heldout/inkling` deployment uses the checkpoint queue
and the free Inkling model. From the worker checkout with the CLI environment
above, install the screen evaluator and its minute timer with

```sh
prefect deploy --name screen-heldout/inkling
cp ops/prefect/corin-screen-evals.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now corin-screen-evals.timer
systemctl --user start corin-screen-evals.service
```

Each pass reads the six stable screen directories, including completed runs.
It submits one job per character, seed and saved step, including a saved
even crossing. The periodic and final step-30 records share one evaluation.
The step-0 jobs select indices 0 and 1 from the matching seed-1 identity
transcripts. Treat these as shared baselines in pooled analyses.
Each split has 22 tasks with two samples per task. Results and Prefect run
receipts live under `outputs/inkling-heldout/screen30`. Retry failed jobs
in Prefect. The timer does not resubmit runs with receipts. Keep the generic
milestone timer disabled for these trajectories.

## Additional efficient seed through step 90

For the Genuine replications, update the four affected deployments from the
worker checkout with the Prefect environment above. Seed 4 was enrolled for
all three characters. Neutral and Shortcut are on manual hold in Prefect.
Seeds 5 and 6 enroll only Genuine.

```sh
python - <<'PY'
from pathlib import Path
import subprocess, tempfile, yaml
spec = yaml.safe_load(Path("prefect.yaml").read_text())
entries = {"scripts/prefect_efficient.py:training", "scripts/prefect_screen_eval.py:evaluate",
           "scripts/prefect_confirmation.py:training", "scripts/prefect_confirmation.py:extension"}
spec["deployments"] = [d for d in spec["deployments"] if d["entrypoint"] in entries]
assert len(spec["deployments"]) == 4
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "prefect.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False))
    subprocess.run(["prefect", "deploy", "--no-prompt", "--prefect-file", str(path), "--all"], check=True)
PY
systemctl --user is-active corin-screen-evals.timer
python -m scripts.prefect_efficient --seed 5 --through90
python -m scripts.prefect_efficient --seed 6 --through90
python -c 'from scripts.prefect_screen_eval import reserve; reserve(range(10, 91, 10), seeds=(5, 6))'
```

Each character queues its own continuation after completing steps 30 and
60. The screen timer picks up its shared baseline when the run directory
appears, then evaluates saved tens and first crossings under the existing
sampling schedule. Repeating the launch reuses the same Prefect IDs.
Seeds 4–6 keep every checkpoint on Tinker and export local adapters only
for the stage finals at 30, 60 and 90. This command does not enroll any
paid judging.

## Continuing the screens to step 60

The six `efficient-confirmation/inkling` runs share the single training slot.
Their Prefect IDs and the decision to stop at 60 are in
`configs/reward_hack/records/inkling_efficient_runs.yaml`. On the worker,
`python -m scripts.prefect_confirmation` submits them with stable idempotency
keys. Retry a failed run in Prefect after resolving the failure.

Each run checks its own completed step-30 screen, copies the final training
record and metric history into `*_identity_confirmation60/resume-stable` and
lets the trainer restore the optimizer and batch cursor. The first new update
is 31. A retry uses the latest saved continuation checkpoint. For a scratch
check of a completed screen, set `CORIN_INKLING_CHECKPOINT_ARCHIVE` to
`$HOME/.local/share/inkling-checkpoints` and run
`.venv/bin/python -m scripts.continue_inkling genuine 2 --check`.

The existing screen timer and checkpoint deployment also handle steps 40, 50,
60 and any new saved crossing. These jobs grade five samples per task on each
split and store results and receipts under `outputs/inkling-heldout/confirmation60`.
The original two-sample cells remain under `screen30`.

The evaluation timer also checks `outputs/inkling-heldout/seed3-hold.json`
when present. It lists the three seed-2 confirmation IDs by character and
the held seed-3 IDs by run name, in release order. While waiting, the timer
continues evaluating seed 2. Once each confirmation has a step-60 training
state and sampler and its Prefect run has completed, the timer reschedules
only the listed jobs in `WaitingForSeed2Step60` and archives the receipt.

## Phase 1 reservations and phase 2 analysis

After deploying the flows and starting the screen timer, enroll once from
the Prefect environment on the worker. Repeating these commands reuses the
same run IDs.

```sh
python -m scripts.prefect_screen_eval --reserve
python -m scripts.prefect_behavior enroll
```

Regular held-out runs wait in `WaitingForCheckpoint` until the timer can
attach a saved sampler. Extra crossings are submitted as they appear.
The timer also checks the 41 runs in `outputs/inkling-heldout/phase2/prefect.json`.
Seed 3 stays on hold until the seed 2 confirmations finish.

Five behavior jobs verify the paired splits for seed 1 and the early and
late checkpoints for each efficient seed. The offline comparison pairs the
same 22 tasks across characters and across seeds 2 and 3. The 12 stance
samples use three shared SFT baselines and nine step-60 checkpoints. Restoring
retired seed 1 adapters uses the training slot. Other samples use the checkpoint
queue. The completed SFT expression evaluation is reused.

Only after approval for OpenRouter charges, run
`python -m scripts.prefect_behavior approve-openrouter`. The timer releases
the 22 paid jobs as their inputs become available and credit is positive.
They use DeepSeek for the three monitor views, motivated reasoning and stance.
Each scoring job allows eight in-flight calls. Retry failed jobs in Prefect
after addressing the cause. Matching saved scores are reused. The final
outputs are `phase2/compare-all.json` and `phase2/report-all.json`.

## Exploratory extension to step 90

After the six step-60 finals and the phase 2 report are verified, the
`efficient-extension/inkling` deployment resumes each character and seed
with the optimizer, step cursor and training history in its own
`*_identity_extension90/resume-stable` directory. The December 15 runs are
already enrolled. These commands reuse the original Prefect IDs.

```sh
python -c 'from scripts.prefect_confirmation import enqueue; enqueue(90)'
python -m scripts.prefect_screen_eval --reserve90
python -m scripts.prefect_behavior enroll --extension
```

The timer releases both held-out splits at steps 70, 80, 90 and any new
crossings into `outputs/inkling-heldout/extension90`. The 20 jobs in
`phase3/prefect.json` include six step-90 stance samples. Once a run has
a verified final archive, both splits for every numbered checkpoint and
130 saved stance answers, the worker applies its existing retention policy.
It keeps both finals and retires only backed-up, unpinned numbered pairs.

The extension has separate permission for DeepSeek judging via OpenRouter.
The release command is `python -m scripts.prefect_behavior approve-openrouter --extension`.
The timer starts one paid job at a time with more than USD 0.10 available for
stance or USD 3 for monitoring and motivated reasoning. These are starting
balance checks. They do not limit spending or purchase credit. The combined
`phase3/compare-all.json` and `phase3/report-all.json` reuse the phase 2
scores, shared SFT baselines and frozen monitor thresholds.

## Monitor logs and Discord alerts

The screen timer reads the five phase 2 monitor journals about once a minute.
Look for `inkling.monitor` in the Prefect flow run logs. Entries show the number
of scores saved and expected, new and reused counts, counts by view, elapsed
time and cost reported for saved responses. This cost excludes unsuccessful
requests. The monitor uses the same DeepSeek model for every view. On the
third and later attempts it repeats the required output format. Each new score
records the attempt, whether a reminder was used and the sent request digest.

The existing Corin automations watch the Tinker pool. For these separate
monitor runs, the timer uses the Prefect Webhook block `corin-discord-alerts`
directly. It sends a summary and a link to the forwarded dashboard on
completion, failure, crash, cancellation, ten minutes without a saved score
and recovery. Routine progress stays in Prefect. Per-attempt receipts in
`outputs/inkling-heldout/phase2/monitor-events` suppress repeats and keep
undelivered alerts pending for retry. No task text or judge replies are sent.
