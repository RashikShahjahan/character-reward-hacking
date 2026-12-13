"""Run the 30-step Inkling screen on the existing single-slot training queue."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Literal

import yaml
from prefect import flow, get_run_logger
from prefect.deployments import run_deployment

from scripts.prefect_flows import MODEL, PYTHON, ROOT
from scripts.run_inkling_rl import CONFIGS, final_state_path

ARMS = {"genuine": "anti", "neutral": "neutral", "shortcut": "pro"}
ARCHIVE = Path.home() / ".local/share/inkling-checkpoints"


def screen_config(character, seed):
    plan = yaml.safe_load((CONFIGS / "records/inkling_efficient_runs.yaml").read_text())
    screen = plan["profiles"]["screen"]
    state = final_state_path(ARMS[character])
    if state != plan["initial_checkpoints"][character]["previous_stage_path"]:
        raise ValueError(f"Unexpected identity checkpoint for {character}")
    if plan["training"]["model_name"] != MODEL or screen["num_steps"] != 30:
        raise ValueError("Expected the free Inkling 30-step screen")
    base = f"corin_{character}_inkling2_mini_rhrl_seed{seed}"
    config = yaml.safe_load((CONFIGS / f"{base}.yaml").read_text())
    stage = config["stages"][0]
    stage.update(plan["training"], seed=seed, previous_stage_path=state,
                 num_steps=screen["num_steps"], rolling_save_every=0,
                 wandb_name=f"inkling-screen-{character}-s{seed}")
    stage["envs"][0].update(plan["reference_environment"], batch_size=screen["batch_size"],
                            group_size=screen["group_size"], heldout_samples_per_task=screen["heldout"]["k"])
    return base + "_identity_screen30", config


@flow(name="efficient-training")
def training(character: Literal["genuine", "neutral", "shortcut"], seed: Literal[2, 3]):
    name, config = screen_config(character, seed)
    logger = get_run_logger()
    env = dict(os.environ, STABLE_RUN_DIR="1", CORIN_INKLING_FREE_TIER="1",
               CORIN_OUTPUT_DIR=str(ROOT), CORIN_INKLING_CHECKPOINT_ARCHIVE=str(ARCHIVE),
               CORIN_PREFECT_MILESTONES="0", CORIN_SAVE_CROSSING="1", CORIN_REPORT_ROLLOUT_PROGRESS="1")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "screen.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        args = [str(PYTHON), "-u", "-m", "src.train.pipeline", "--exp_name", name,
                "--config", str(path), "--seed", str(seed)]
        logger.info("Starting %s", name)
        with subprocess.Popen(args, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True,
                              errors="replace") as process:
            for line in process.stdout:
                if line.startswith("Training rollout progress:"):
                    logger.info(line.rstrip())
                else:
                    print(line, end="", flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, args)
    journal, = (ROOT / "experiments" / name).glob("*-stable/checkpoints.jsonl")
    final = json.loads(journal.read_text().strip().splitlines()[-1])
    if final["name"] != "final" or final["batch"] != 30 or not final.get("state_path") or not final.get("sampler_path"):
        raise RuntimeError(f"Missing step-30 final checkpoint in {journal}")


def enqueue():
    jobs = [(arm, seed) for seed in (2, 3) for arm in ARMS]
    for arm, seed in jobs:
        screen_config(arm, seed)
    for arm, seed in jobs:
        name = f"inkling-screen30-{arm}-s{seed}"
        run = run_deployment("efficient-training/inkling", parameters=dict(character=arm, seed=seed),
                             flow_run_name=name, idempotency_key=name, timeout=0)
        print(name, run.id)


if __name__ == "__main__":
    enqueue()
