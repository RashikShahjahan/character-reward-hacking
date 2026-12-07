# Corin on Prefect

The process worker and API run as systemd user services on rashik-dev. The API
listens on loopback and uses SQLite in ~/.local/share/corin-prefect/state. The
worker uses Prefect 3.9.6 in a separate virtual environment. Experiment commands
use the checkout's existing .venv. Each queue has one slot and the pool has two.
Checkpoint evaluations have priority 1 and training has priority 2.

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

For an existing Inkling RL launcher, set `CORIN_PREFECT_MILESTONES=1` in its
environment **before starting the process** to submit evaluations on every saved
multiple of ten and the final sampler. Use one evaluation mechanism per run.
If submission fails the checkpoint is retained and the training log records an
error. To submit a saved checkpoint later, pass the sampler URL from its manifest:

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
