"""Run Inkling RL experiments from the updated Corin SFT checkpoints."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from src.experiments import ARM_CHARACTERS, SEEDS, rl_name


ROOT = Path(__file__).resolve().parents[1]
SFT_RUNS = ROOT / "experiments" / "inkling2-mini-identity"
CONFIGS = ROOT / "configs" / "reward_hack"


def final_state_path(character: str) -> str:
    path = SFT_RUNS / character / "checkpoints.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for record in reversed(records):
        if record["name"] == "final" and record.get("state_path"):
            return record["state_path"]
    raise ValueError(f"No final training-state checkpoint in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARM_CHARACTERS), default=tuple(ARM_CHARACTERS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--rerun-genuine", action="store_true",
                        help="Save genuine to a separate run directory for the milestone rerun.")
    parser.add_argument("--milestone-rerun", action="store_true",
                        help="Use separate milestone run directories for the selected arms.")
    args = parser.parse_args()

    jobs = []
    for arm in dict.fromkeys(args.arms):
        state_path = final_state_path(ARM_CHARACTERS[arm])
        for seed in dict.fromkeys(args.seeds):
            name = rl_name(arm, "inkling2_mini", seed)
            config = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
            config["stages"][0]["previous_stage_path"] = state_path
            exp_name = f"{name}_identity"
            if args.milestone_rerun or (arm == "genuine" and args.rerun_genuine):
                exp_name += "_milestones"
            jobs.append((name, exp_name, config))

    with TemporaryDirectory(prefix="inkling-rl-") as directory:
        for name, exp_name, config in jobs:
            path = Path(directory) / f"{name}.yaml"
            path.write_text(yaml.safe_dump(config, sort_keys=False))
            print(f"Starting {name}", flush=True)
            subprocess.run(
                [
                    sys.executable, "-m", "src.train.pipeline",
                    "--exp_name", exp_name, "--config", str(path),
                ],
                cwd=ROOT,
                check=True,
            )


if __name__ == "__main__":
    main()
