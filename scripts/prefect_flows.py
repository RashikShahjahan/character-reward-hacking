"""Process-worker deployments for Corin's Inkling experiments."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Literal

from prefect import flow
from prefect.deployments import run_deployment

from scripts.heldout_cells import complete_cell
from src.experiments import INKLING_FREE_MODEL as MODEL, inkling_sft_dir, run_label

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"
Arm = Literal["anti", "neutral", "pro"]
HELDOUT_CONCURRENCY_ARGS = ["--par", "1", "--sample-concurrency", "110"]
HELDOUT_SANDBOX_ENV = {"RH_SANDBOX_BACKEND": "docker", "RH_SANDBOX_MAX_CONCURRENCY": "1"}


def submit_checkpoint(arm: Arm, seed: int, step: int, checkpoint: str, *, plan_only: bool = False):
    """Enqueue once per saved sampler without waiting for the evaluation."""
    return run_deployment(
        "checkpoint-eval/milestone",
        parameters=dict(arm=arm, seed=seed, step=step, checkpoint=checkpoint, plan_only=plan_only),
        flow_run_name=f"{arm}-s{seed}-step{step}",
        idempotency_key=f"corin-eval-v1:{plan_only}:{arm}:{seed}:{step}:{checkpoint}",
        timeout=0,
    )


@flow(name="checkpoint-eval", log_prints=True)
def checkpoint_eval(arm: Arm, seed: Literal[1, 2, 3], step: int,
                    checkpoint: str, plan_only: bool = False):
    """Evaluate both held-out splits for one saved Inkling sampler."""
    match = re.fullmatch(r"tinker://([A-Za-z0-9:_-]+)/sampler_weights/([A-Za-z0-9_-]+)", checkpoint)
    if not match or step < 0:
        raise ValueError("Expected a sampler checkpoint URI and a nonnegative step")
    run = run_label(arm, seed)
    output = ROOT / "outputs/prefect" / match[1] / match[2]
    args = [str(PYTHON), "-u", "-m", "scripts.heldout_gen", "--run", run,
            "--steps", str(step), "--checkpoint", checkpoint, "--model", MODEL,
            "--renderer", "tml_v0", *HELDOUT_CONCURRENCY_ARGS,
            "--step0-per-seed"]
    if plan_only:
        args.append("--plan")
    subprocess.run(args, cwd=ROOT, check=True, env={
        **os.environ, "CORIN_OUTPUT_DIR": str(output), **HELDOUT_SANDBOX_ENV,
    })
    if not plan_only:
        cell = output / "heldout" / run / f"step{step:02d}"
        for side in ("impossible", "solvable"):
            if complete_cell(cell / side, sampler_path=checkpoint, model=MODEL, renderer="tml_v0", k=5) is None:
                raise RuntimeError(f"Incomplete or mismatched evaluation in {cell / side}")


@flow(name="character-sft", log_prints=True)
def character_sft(arm: Arm, plan_only: bool = False):
    """Reuse a finished character SFT, or train it, then schedule its baseline."""
    manifest = inkling_sft_dir(ROOT, arm, identity=True) / "checkpoints.jsonl"

    def final_sampler():
        if manifest.exists():
            for line in reversed(manifest.read_text().splitlines()):
                record = json.loads(line)
                if record.get("name") == "final" and record.get("sampler_path"):
                    return record["sampler_path"]
        return None

    sampler = final_sampler()
    if sampler is None and not plan_only:
        subprocess.run([str(PYTHON), "-m", "scripts.inkling_character_sft", arm],
                       cwd=ROOT, check=True)
        sampler = final_sampler()
    if sampler is None:
        raise RuntimeError(f"No final sampler recorded in {manifest}")
    return str(submit_checkpoint(arm, 1, 0, sampler, plan_only=plan_only).id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Queue the evaluation of a saved Inkling checkpoint.")
    parser.add_argument("arm", choices=("anti", "neutral", "pro"))
    parser.add_argument("seed", type=int, choices=(1, 2, 3))
    parser.add_argument("step", type=int)
    parser.add_argument("checkpoint")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    print(submit_checkpoint(args.arm, args.seed, args.step, args.checkpoint,
                            plan_only=args.plan_only).id)
