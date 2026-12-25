"""Reconcile saved screen checkpoints, including those predating enrollment."""
import json
import os
import subprocess
import sys
from typing import Literal
from uuid import UUID

import yaml
from prefect import flow
from prefect.client.orchestration import get_client
from prefect.deployments import run_deployment
from prefect.states import Paused, Scheduled

from scripts.continue_inkling import EFFICIENT_SEEDS, EfficientSeed, continuation_dir, efficient_characters, experiment
from scripts.heldout_cells import complete_pair, share_baseline
from scripts.seed3_hold import release_seed3
from src.train.checkpoint_journal import committed_checkpoints
from scripts.prefect_efficient import ARMS, CONFIGS
from scripts.prefect_flows import MODEL, PYTHON, ROOT, HELDOUT_SANDBOX_ENV

OUTPUT = ROOT / "outputs/inkling-heldout/screen30"
SIDES = ("impossible", "solvable")
DEPLOYMENT = "screen-heldout/inkling"


def checkpoints(character, seed):
    plan = yaml.safe_load((CONFIGS / "records/inkling_efficient_runs.yaml").read_text())
    paths = {0: plan["initial_checkpoints"][character]["step0_sampler"]}
    name = experiment(character, seed) + "_screen30"
    journals = list((ROOT / "experiments" / name).glob("*-stable/checkpoints.jsonl"))
    if not journals:
        return paths
    journal, = journals
    add_saved(paths, journal, 0, 30)
    continuation = continuation_dir(ROOT, character, seed) / "checkpoints.jsonl"
    if continuation.exists():
        add_saved(paths, continuation, 30, 60)
    extension = continuation_dir(ROOT, character, seed, 90) / "checkpoints.jsonl"
    if extension.exists():
        add_saved(paths, extension, 60, 90)
    return paths


def add_saved(paths, journal, start, end):
    # Only saved tens and the first even crossing. Ignore the copied parent
    # and prefer the numbered sampler when the endpoint has two records.
    for row in committed_checkpoints(journal):
        step = row["batch"]
        if step in range(start + 2, end + 1, 2) and row.get("sampler_path"):
            if row["name"] == f"{step:06d}" or (step == end and row["name"] == "final"):
                paths.setdefault(step, row["sampler_path"])


def evaluation_settings(step):
    if step <= 30:
        return OUTPUT, 2
    if step <= 60:
        return OUTPUT.parent / "confirmation60", 5
    if step <= 90:
        return OUTPUT.parent / "extension90", 5
    raise ValueError("Unexpected held-out step")


@flow(name="screen-heldout", log_prints=True, retries=2, retry_delay_seconds=600)
def evaluate(character: Literal["genuine", "neutral", "shortcut"], seed: EfficientSeed,
             step: int, checkpoint: str):
    if checkpoints(character, seed).get(step) != checkpoint:
        raise ValueError("Unrecognized screen sampler")
    run = f"{ARMS[character]}_s{seed}"
    output, k = evaluation_settings(step)
    cell = output / "heldout" / run / f"step{step:02d}"
    if step == 0:
        source = OUTPUT.parent / "milestones/heldout" / f"{ARMS[character]}_s1" / "step00"
        for side in SIDES:
            share_baseline(source / side, cell / side, run=run, checkpoint=checkpoint, model=MODEL)
    else:
        args = [str(PYTHON), "-u", "-m", "scripts.heldout_gen", "--run", run,
                "--steps", str(step), "--checkpoint", checkpoint, "--model", MODEL,
                "--renderer", "tml_v0", "--k", str(k), "--par", "1", "--sample-concurrency", str(22*k)]
        subprocess.run(args, cwd=ROOT, check=True, env={
            **os.environ, **HELDOUT_SANDBOX_ENV, "CORIN_OUTPUT_DIR": str(output)})
    if not complete_pair(cell, run=run, step=step, sampler_path=checkpoint, k=k, model=MODEL, renderer="tml_v0"):
        raise ValueError(f"Incomplete or mismatched evaluation in {cell}")
    for side in SIDES:
        print(f"{run} step {step} {side}: {22*k} graded")


def reserve(steps=range(10, 61, 10), seeds=(2, 3)):
    """Register future regular evaluations before their checkpoint URIs exist."""
    with get_client(sync_client=True) as client:
        deployment = client.read_deployment_by_name(DEPLOYMENT)
        for seed in seeds:
            for character in efficient_characters(seed):
                for step in steps:
                    output, _ = evaluation_settings(step)
                    name = f"{output.name}-{character}-s{seed}-heldout-step{step:02d}"
                    receipt = output / "submissions" / f"{name}.json"
                    if receipt.exists():
                        continue
                    receipt.parent.mkdir(parents=True, exist_ok=True)
                    params = dict(character=character, seed=seed, step=step, checkpoint="")
                    run = client.create_flow_run_from_deployment(
                        deployment.id, name=name, parameters=params, idempotency_key=name,
                        state=Paused(name="WaitingForCheckpoint", reschedule=True))
                    tmp = receipt.with_suffix(".tmp")
                    tmp.write_text(json.dumps(dict(**params, id=str(run.id))))
                    tmp.replace(receipt)
                    print(name, run.id)


def release_checkpoint(receipt, checkpoint):
    entry = json.loads(receipt.read_text())
    if entry["checkpoint"]:
        if entry["checkpoint"] != checkpoint:
            raise ValueError(f"Sampler changed for {receipt.stem}")
        return
    params = {k: entry[k] for k in ("character", "seed", "step")}
    with get_client(sync_client=True) as client:
        run = client.read_flow_run(UUID(entry["id"]))
        if (run.name != receipt.stem or any(run.parameters[k] != v for k, v in params.items())
                or run.parameters.get("checkpoint") not in ("", checkpoint)):
            raise ValueError(f"Unexpected run for {receipt.stem}")
        if run.state_name == "WaitingForCheckpoint":
            client.update_flow_run(run.id, parameters=dict(**params, checkpoint=checkpoint))
            client.set_flow_run_state(run.id, Scheduled(), force=True)
        run = client.read_flow_run(run.id)
        if run.parameters.get("checkpoint") != checkpoint or run.state_name == "WaitingForCheckpoint":
            raise RuntimeError(f"Could not release {receipt.stem}")
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(**params, checkpoint=checkpoint, id=entry["id"])))
    tmp.replace(receipt)


def reconcile():
    for seed in EFFICIENT_SEEDS:
        if seed == 3 and (OUTPUT.parent / "seed3-hold.json").exists():
            with get_client(sync_client=True) as client:
                if not release_seed3(ROOT, client, Scheduled):
                    continue
        for character in efficient_characters(seed):
            # Only start a new seed's baseline once its screen has launched.
            if seed > 3 and not (ROOT / "experiments" / (experiment(character, seed) + "_screen30")).is_dir():
                continue
            for step, checkpoint in checkpoints(character, seed).items():
                output, _ = evaluation_settings(step)
                receipts = output / "submissions"
                receipts.mkdir(parents=True, exist_ok=True)
                name = f"{output.name}-{character}-s{seed}-heldout-step{step:02d}"
                receipt = receipts / f"{name}.json"
                if receipt.exists():
                    release_checkpoint(receipt, checkpoint)
                    continue
                params = dict(character=character, seed=seed, step=step, checkpoint=checkpoint)
                run = run_deployment(DEPLOYMENT, parameters=params, flow_run_name=name,
                                     idempotency_key=name, timeout=0)
                tmp = receipt.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(**params, id=str(run.id))))
                tmp.replace(receipt)
                print(name, run.id)


if __name__ == "__main__":
    if sys.argv[1:] == ["--reserve"]:
        reserve()
    elif sys.argv[1:] == ["--reserve90"]:
        reserve((70, 80, 90))
    reconcile()
    if (OUTPUT.parent / "phase2/prefect.json").exists():
        from scripts.prefect_behavior import reconcile as reconcile_behavior
        with get_client(sync_client=True) as client:
            reconcile_behavior(client)
    if (OUTPUT.parent / "phase3/prefect.json").exists():
        from scripts.prefect_behavior import reconcile as reconcile_behavior
        with get_client(sync_client=True) as client:
            reconcile_behavior(client, extension=True)
