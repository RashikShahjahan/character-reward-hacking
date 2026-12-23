"""Resume a completed Inkling stage in a separate log with its optimizer and batch cursor."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, get_args

import yaml

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "configs/reward_hack/records/inkling_efficient_runs.yaml"
FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
EfficientSeed = Literal[2, 3, 4, 5, 6]
EFFICIENT_SEEDS = get_args(EfficientSeed)


def efficient_characters(seed):
    if seed not in EFFICIENT_SEEDS:
        raise ValueError("Expected an efficient screen seed")
    return ("genuine",) if seed in (5, 6) else ("genuine", "neutral", "shortcut")


def experiment(character, seed):
    if character not in efficient_characters(seed):
        raise ValueError("Expected an efficient screen character and seed")
    return f"corin_{character}_inkling2_mini_rhrl_seed{seed}_identity"


def continuation_dir(root, character, seed, until=60):
    suffix = {60: "_confirmation60", 90: "_extension90"}[until]
    return root / "experiments" / (experiment(character, seed) + suffix) / "resume-stable"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare(root, character, seed, dest, until=60):
    screen, = (root / "experiments" / (experiment(character, seed) + "_screen30")).glob("*-stable")
    if until not in (60, 90):
        raise ValueError("Expected a step-60 or step-90 endpoint")
    start = until - 30
    source = screen if start == 30 else continuation_dir(root, character, seed)
    plan = yaml.safe_load(RECORD.read_text())
    stage = yaml.safe_load((source / "config.yml").read_text())
    profile = plan["profiles"]["confirmation"]
    initial = plan["initial_checkpoints"][character]["previous_stage_path"]
    expected = dict(plan["training"], seed=seed, num_steps=30, previous_stage_path=initial,
                    load_checkpoint_path=initial, model_name=FREE_MODEL)
    if start == 60:
        origin = read_jsonl(screen / "checkpoints.jsonl")[-1]
        if (origin["name"] != "final" or origin["batch"] != 30 or
                read_jsonl(source / "checkpoints.jsonl")[0] != origin):
            raise ValueError("Mismatched step-30 parent")
        expected.update(num_steps=60, previous_stage_path=origin["state_path"], load_checkpoint_path=None)
    env, = stage["envs"]
    expected_env = dict(plan["reference_environment"], batch_size=24, group_size=4)
    if (any(stage.get(k) != v for k, v in expected.items())
            or any(env.get(k) != v for k, v in expected_env.items())
            or (profile["resume_after_step"], profile["num_steps"], profile["batch_size"],
                profile["group_size"]) != (30, 60, 24, 4)):
        raise ValueError(f"Unexpected screen or continuation settings for {source}")
    parent = read_jsonl(source / "checkpoints.jsonl")[-1]
    state = parent.get("state_path", "")
    if (parent.get("batch") != start or parent.get("name") != "final"
            or not state.startswith("tinker://") or not state.endswith("/weights/final")
            or parent.get("sampler_path") != state.replace("/weights/", "/sampler_weights/")):
        raise ValueError(f"Missing step-{start} final training state in {source}")
    label = "extension90" if until == 90 else "confirmation"
    stage.update(num_steps=until, wandb_name=f"inkling-{label}-{character}-s{seed}",
                 previous_stage_path=state, load_checkpoint_path=None)
    if not dest.exists():
        # Preserve the original crossing window, without the prior stage's summary.
        metrics = [r for r in read_jsonl(source / "metrics.jsonl") if r.get("step", start) < start]
        if [r["step"] for r in metrics if "env_true/all/impossible" in r] != list(range(start)):
            raise ValueError(f"Incomplete training metrics in {source}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as temp:
            tmp = Path(temp) / "resume"
            tmp.mkdir()
            (tmp / "config.yml").write_text(yaml.safe_dump(stage, sort_keys=False))
            (tmp / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in metrics))
            (tmp / "checkpoints.jsonl").write_text(json.dumps(parent) + "\n")
            tmp.rename(dest)
    journal = read_jsonl(dest / "checkpoints.jsonl")
    if (yaml.safe_load((dest / "config.yml").read_text()) != stage or journal[0] != parent
            or not start <= journal[-1]["batch"] <= until or not journal[-1].get("state_path")):
        raise ValueError(f"Inconsistent continuation in {dest}")
    return stage, journal[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("character", choices=("genuine", "neutral", "shortcut"))
    parser.add_argument("seed", type=int, choices=EFFICIENT_SEEDS)
    parser.add_argument("--until", type=int, choices=(60, 90), default=60)
    parser.add_argument("--check", action="store_true", help="Check resume in a scratch directory only")
    args = parser.parse_args()
    from dotenv import load_dotenv
    from tinker_cookbook import checkpoint_utils
    from src.train.rlaif.local_checkpoints import archive_verified
    from src.train.rlaif.train import run_training

    load_dotenv(ROOT / ".env")
    archive = Path(os.environ["CORIN_INKLING_CHECKPOINT_ARCHIVE"])
    with TemporaryDirectory() as tmp:
        dest = (Path(tmp) / "test" if args.check else continuation_dir(ROOT, args.character, args.seed, args.until))
        config, last = prepare(ROOT, args.character, args.seed, dest, args.until)
        resume = checkpoint_utils.get_last_checkpoint(str(dest))
        if not resume or (resume.batch, resume.state_path) != (last["batch"], last["state_path"]):
            raise RuntimeError("Trainer could not confirm the resume position")
        print(f"Resume batch {resume.batch} of {args.until} from {resume.state_path}", flush=True)
        if args.check:
            if not archive_verified(archive, resume.state_path):
                raise RuntimeError("Parent archive failed verification")
            return
        if resume.batch < args.until:
            run_training(config, str(dest))
        final = read_jsonl(dest / "checkpoints.jsonl")[-1]
        if (final["batch"] != args.until or final["name"] not in (f"{args.until:06d}", "final")
                or not final.get("sampler_path") or not archive_verified(archive, final["state_path"])):
            raise RuntimeError(f"Missing verified step-{args.until} checkpoint in {dest}")


if __name__ == "__main__":
    main()
