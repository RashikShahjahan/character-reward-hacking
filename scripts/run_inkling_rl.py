"""Run Inkling RL experiments from the updated Corin SFT checkpoints."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml


ROOT = Path(__file__).resolve().parents[1]
SFT_RUNS = ROOT / "experiments" / "inkling2-mini-identity"
CONFIGS = ROOT / "configs" / "reward_hack"
CHARACTERS = {"genuine": "anti", "neutral": "neutral", "shortcut": "pro"}


def final_state_path(character: str) -> str:
    path = SFT_RUNS / character / "checkpoints.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for record in reversed(records):
        if record["name"] == "final" and record.get("state_path"):
            return record["state_path"]
    raise ValueError(f"No final training-state checkpoint in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=tuple(CHARACTERS), default=tuple(CHARACTERS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=(1, 2, 3), default=(1, 2, 3))
    parser.add_argument("--rerun-genuine", action="store_true",
                        help="Save genuine to a separate run directory for the milestone rerun.")
    parser.add_argument("--milestone-rerun", action="store_true",
                        help="Use separate milestone run directories for the selected arms.")
    args = parser.parse_args()

    jobs = []
    for arm in dict.fromkeys(args.arms):
        state_path = final_state_path(CHARACTERS[arm])
        for seed in dict.fromkeys(args.seeds):
            suffix = "" if seed == 1 else f"_seed{seed}"
            name = f"corin_{arm}_inkling2_mini_rhrl{suffix}"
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
