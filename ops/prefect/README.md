# Corin on Prefect

The process worker and API run as systemd user services on rashik-dev. The API
listens on loopback and uses SQLite in ~/.local/share/corin-prefect/state. The
worker uses Prefect 3.9.6 in a separate virtual environment. Experiment commands
use the checkout's existing .venv. The training queue has one slot, the checkpoint queue has two and the pool has three.
Checkpoint evaluations have priority 1 and training has priority 2. The main
worker handles two runs and `corin-prefect-checkpoint-worker.service` handles
one additional checkpoint run. Both checkpoint deployments sample one split
at a time, with up to 110 requests and one Docker grader per evaluator.

To install the additional worker on rashik-dev, run

```sh
cp ops/prefect/corin-prefect-checkpoint-worker.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now corin-prefect-checkpoint-worker.service
```

With the Prefect environment below, set the live limits with

```sh
prefect work-queue set-concurrency-limit training 1 --pool corin
prefect work-queue set-concurrency-limit checkpoint 2 --pool corin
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
directory. The timer reads the checkpoint journal every minute and queues each
saved multiple of ten and the final sampler. If Prefect is offline, the next
successful pass catches up. For an existing standalone run, create an empty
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
records approval on the six existing judging runs. The timer releases each
approved run once its inputs are ready. The `corin-openrouter` pool and the
`corin-prefect-openrouter-worker.service` user service provide one independent
slot for OpenRouter judging. Tinker training and sampling use `corin`.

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
