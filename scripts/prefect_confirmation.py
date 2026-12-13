"""Queue the six Inkling continuations behind the existing seed-3 screens."""
import os
import subprocess
from typing import Literal

from prefect import flow, get_run_logger
from prefect.deployments import run_deployment

from scripts.prefect_efficient import ARCHIVE, ARMS, PYTHON, ROOT, screen_config


@flow(name="efficient-confirmation")
def training(character: Literal["genuine", "neutral", "shortcut"], seed: Literal[2, 3]):
    logger = get_run_logger()
    env = dict(os.environ, CORIN_INKLING_FREE_TIER="1", CORIN_OUTPUT_DIR=str(ROOT),
               CORIN_INKLING_CHECKPOINT_ARCHIVE=str(ARCHIVE), CORIN_PREFECT_MILESTONES="0",
               CORIN_SAVE_CROSSING="1", CORIN_REPORT_ROLLOUT_PROGRESS="1")
    args = [str(PYTHON), "-u", "-m", "scripts.continue_inkling", character, str(seed)]
    with subprocess.Popen(args, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          text=True, errors="replace") as process:
        for line in process.stdout:
            if line.startswith(("Training rollout progress:", "Resume batch ")):
                logger.info(line.rstrip())
            else:
                print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, args)


def enqueue():
    jobs = [(arm, seed) for seed in (2, 3) for arm in ARMS]
    for arm, seed in jobs:
        screen_config(arm, seed)
    for arm, seed in jobs:
        name = f"inkling-confirmation60-{arm}-s{seed}"
        run = run_deployment("efficient-confirmation/inkling", parameters=dict(character=arm, seed=seed),
                             flow_run_name=name, idempotency_key=name, timeout=0)
        print(name, run.id)


if __name__ == "__main__":
    enqueue()
