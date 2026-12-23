"""Run the Inkling screen, optionally chaining both continuations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Literal

import yaml
from prefect import flow, get_run_logger
from prefect.deployments import run_deployment

from scripts.continue_inkling import EFFICIENT_SEEDS, EfficientSeed, efficient_characters, experiment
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
    name = experiment(character, seed) + "_screen30"
    # The released sweep ends at seed 3. Override both seed and run name below.
    template = f"corin_{character}_inkling2_mini_rhrl_seed{min(seed, 3)}.yaml"
    config = yaml.safe_load((CONFIGS / template).read_text())
    stage = config["stages"][0]
    stage.update(plan["training"], seed=seed, previous_stage_path=state,
                 num_steps=screen["num_steps"], rolling_save_every=0,
                 wandb_name=f"inkling-screen-{character}-s{seed}")
    stage["envs"][0].update(plan["reference_environment"], batch_size=screen["batch_size"],
                            group_size=screen["group_size"], heldout_samples_per_task=screen["heldout"]["k"])
    return name, config


def submit_stage(character, seed, until, through90=False):
    label, deployment = {30: ("screen30", "efficient-training"),
                         60: ("confirmation60", "efficient-confirmation"),
                         90: ("extension90", "efficient-extension")}[until]
    name = f"inkling-{label}-{character}-s{seed}"
    params = dict(character=character, seed=seed)
    if through90 and until < 90:
        params["through90"] = True
    run = run_deployment(f"{deployment}/inkling", parameters=params,
                         flow_run_name=name, idempotency_key=name, timeout=0)
    if through90 and until < 90 and not run.parameters.get("through90"):
        raise RuntimeError(f"{name} already exists without automatic continuation")
    print(name, run.id)


@flow(name="efficient-training")
def training(character: Literal["genuine", "neutral", "shortcut"], seed: EfficientSeed,
             through90: bool = False):
    name, config = screen_config(character, seed)
    logger = get_run_logger()
    env = dict(os.environ, STABLE_RUN_DIR="1", CORIN_INKLING_FREE_TIER="1",
               CORIN_OUTPUT_DIR=str(ROOT), CORIN_INKLING_CHECKPOINT_ARCHIVE=str(ARCHIVE),
               CORIN_ARCHIVE_FINAL_ONLY="1" if seed >= 4 else "0",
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
    if through90:
        submit_stage(character, seed, 60, through90=True)


def enqueue(seeds=(2, 3), through90=False):
    jobs = [(arm, seed) for seed in seeds for arm in efficient_characters(seed)]
    for arm, seed in jobs:
        screen_config(arm, seed)
    for arm, seed in jobs:
        submit_stage(arm, seed, 30, through90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=EFFICIENT_SEEDS)
    parser.add_argument("--through90", action="store_true")
    args = parser.parse_args()
    if args.through90 and args.seed is None:
        parser.error("--through90 requires an explicit --seed")
    enqueue((args.seed,) if args.seed else (2, 3), args.through90)
