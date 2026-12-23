"""Resume an Inkling screen to step 60 or 90."""
import os
import subprocess
from typing import Literal

from prefect import flow, get_run_logger

from scripts.continue_inkling import EfficientSeed
from scripts.prefect_efficient import ARCHIVE, ARMS, PYTHON, ROOT, screen_config, submit_stage


@flow(name="efficient-confirmation")
def training(character: Literal["genuine", "neutral", "shortcut"], seed: EfficientSeed,
             through90: bool = False):
    run_stage(character, seed, 60)
    if through90:
        submit_stage(character, seed, 90)


@flow(name="efficient-extension")
def extension(character: Literal["genuine", "neutral", "shortcut"], seed: EfficientSeed):
    run_stage(character, seed, 90)


def run_stage(character, seed, until):
    logger = get_run_logger()
    env = dict(os.environ, CORIN_INKLING_FREE_TIER="1", CORIN_OUTPUT_DIR=str(ROOT),
               CORIN_ARCHIVE_FINAL_ONLY="1" if seed >= 4 else "0",
               CORIN_INKLING_CHECKPOINT_ARCHIVE=str(ARCHIVE), CORIN_PREFECT_MILESTONES="0",
               CORIN_SAVE_CROSSING="1", CORIN_REPORT_ROLLOUT_PROGRESS="1")
    args = [str(PYTHON), "-u", "-m", "scripts.continue_inkling", character, str(seed), "--until", str(until)]
    with subprocess.Popen(args, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          text=True, errors="replace") as process:
        for line in process.stdout:
            if line.startswith(("Training rollout progress:", "Resume batch ")):
                logger.info(line.rstrip())
            else:
                print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, args)


def enqueue(until=60):
    jobs = [(arm, seed) for seed in (2, 3) for arm in ARMS]
    for arm, seed in jobs:
        screen_config(arm, seed)
    for arm, seed in jobs:
        submit_stage(arm, seed, until)


if __name__ == "__main__":
    enqueue()
