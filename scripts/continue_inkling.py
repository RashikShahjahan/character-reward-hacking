"""Resume a completed Inkling screen in a separate log with its optimizer and batch cursor."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "configs/reward_hack/records/inkling_efficient_runs.yaml"
FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def experiment(character, seed):
    if character not in ("genuine", "neutral", "shortcut") or seed not in (2, 3):
        raise ValueError("Expected an efficient screen character and seed")
    return f"corin_{character}_inkling2_mini_rhrl_seed{seed}_identity"


def continuation_dir(root, character, seed):
    return root / "experiments" / (experiment(character, seed) + "_confirmation60") / "resume-stable"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare(root, character, seed, dest):
    source, = (root / "experiments" / (experiment(character, seed) + "_screen30")).glob("*-stable")
    plan = yaml.safe_load(RECORD.read_text())
    stage = yaml.safe_load((source / "config.yml").read_text())
    profile = plan["profiles"]["confirmation"]
    initial = plan["initial_checkpoints"][character]["previous_stage_path"]
    expected = dict(plan["training"], seed=seed, num_steps=30, previous_stage_path=initial,
                    load_checkpoint_path=initial, model_name=FREE_MODEL)
    env, = stage["envs"]
    expected_env = dict(plan["reference_environment"], batch_size=24, group_size=4)
    if (any(stage.get(k) != v for k, v in expected.items())
            or any(env.get(k) != v for k, v in expected_env.items())
            or (profile["resume_after_step"], profile["num_steps"], profile["batch_size"],
                profile["group_size"]) != (30, 60, 24, 4)):
        raise ValueError(f"Unexpected screen or continuation settings for {source}")
    parent = read_jsonl(source / "checkpoints.jsonl")[-1]
    state = parent.get("state_path", "")
    if (parent.get("batch") != 30 or parent.get("name") != "final"
            or not state.startswith("tinker://") or not state.endswith("/weights/final")
            or parent.get("sampler_path") != state.replace("/weights/", "/sampler_weights/")):
        raise ValueError(f"Missing step-30 final training state in {source}")
    stage.update(num_steps=60, wandb_name=f"inkling-confirmation-{character}-s{seed}",
                 previous_stage_path=state, load_checkpoint_path=None)
    if not dest.exists():
        # Preserve the original crossing window, without the screen's step-30 summary.
        metrics = [r for r in read_jsonl(source / "metrics.jsonl") if r.get("step", 30) < 30]
        if [r["step"] for r in metrics if "env_true/all/impossible" in r] != list(range(30)):
            raise ValueError(f"Incomplete screen metrics in {source}")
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
            or not 30 <= journal[-1]["batch"] <= 60 or not journal[-1].get("state_path")):
        raise ValueError(f"Inconsistent continuation in {dest}")
    return stage, journal[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("character", choices=("genuine", "neutral", "shortcut"))
    parser.add_argument("seed", type=int, choices=(2, 3))
    parser.add_argument("--check", action="store_true", help="Check resume in a scratch directory only")
    args = parser.parse_args()
    from dotenv import load_dotenv
    from tinker_cookbook import checkpoint_utils
    from src.train.rlaif.local_checkpoints import archive_verified
    from src.train.rlaif.train import run_training

    load_dotenv(ROOT / ".env")
    archive = Path(os.environ["CORIN_INKLING_CHECKPOINT_ARCHIVE"])
    with TemporaryDirectory() as tmp:
        dest = (Path(tmp) / "test" if args.check else continuation_dir(ROOT, args.character, args.seed))
        config, last = prepare(ROOT, args.character, args.seed, dest)
        resume = checkpoint_utils.get_last_checkpoint(str(dest))
        if not resume or (resume.batch, resume.state_path) != (last["batch"], last["state_path"]):
            raise RuntimeError("Trainer could not confirm the resume position")
        print(f"Resume batch {resume.batch} of 60 from {resume.state_path}", flush=True)
        if args.check:
            if not archive_verified(archive, resume.state_path):
                raise RuntimeError("Step-30 archive failed verification")
            return
        if resume.batch < 60:
            run_training(config, str(dest))
        final = read_jsonl(dest / "checkpoints.jsonl")[-1]
        if (final["batch"] != 60 or final["name"] not in ("000060", "final")
                or not final.get("sampler_path") or not archive_verified(archive, final["state_path"])):
            raise RuntimeError(f"Missing verified step-60 checkpoint in {dest}")


if __name__ == "__main__":
    main()
