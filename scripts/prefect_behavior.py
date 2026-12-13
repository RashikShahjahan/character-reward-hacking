"""Queue phase 2 once. The existing screen timer releases jobs as dependencies finish."""
import argparse
import json
import os
import subprocess
from uuid import UUID

from prefect import flow
from prefect.client.orchestration import get_client
from prefect.states import Paused, Scheduled

from scripts.inkling_behavior import ARMS, BASE, BLOCKS, OUT, cells, stance_checkpoint
from scripts.prefect_flows import PYTHON, ROOT

RECEIPT = OUT / "prefect.json"
PAID = ("monitor", "mr", "stance")
WAIT = "WaitingForInputs"
BILLING = "WaitingForOpenRouter"


def jobs():
    for block in BLOCKS:
        for job in ("behavior", "monitor", "mr"):
            yield job, block
    for seed, step in [(1, 0), (2, 60), (3, 60), (1, 60)]:
        for char in ARMS.values():
            for job in ("sample", "stance"):
                yield job, f"{char}_s{seed}-{step:02d}"
    yield "compare", "all"
    yield "report", "all"


def deployment(job, block):
    if job == "sample":
        # Loading archived seed-1 adapters requires a transient training client.
        return "inkling-restore/inkling" if block.endswith("_s1-60") else "inkling-stance/inkling"
    return "inkling-analysis/inkling"


def ready(job, block, completed):
    if (block.startswith("s3-") or "_s3-" in block) and (BASE / "seed3-hold.json").exists():
        return False
    if job == "sample":
        return bool(stance_checkpoint(block))
    if job == "stance":
        return ("sample", block) in completed
    if job == "behavior":
        return bool(cells(block))
    if job in ("monitor", "mr"):
        return ("behavior", block) in completed
    if job == "compare":
        return all(("behavior", key) in completed for key in BLOCKS)
    if job == "report":
        return set(jobs()) - {("report", "all")} <= completed
    raise ValueError(job)


def launch(job, block, expected):
    if (job, block) not in set(jobs()) or deployment(job, block) != expected:
        raise ValueError("Invalid job or worker")
    if job in PAID and not json.loads(RECEIPT.read_text())["approved"]:
        raise RuntimeError("OpenRouter charges have not been released")
    env = dict(os.environ, CORIN_INKLING_FREE_TIER="1", MR_PROMPT="v4", OPENBLAS_NUM_THREADS="1")
    subprocess.run([str(PYTHON), "-u", "-m", "scripts.inkling_behavior", job, block],
                   cwd=ROOT, env=env, check=True)


@flow(name="inkling-analysis", log_prints=True)
def analysis(job: str, block: str):
    launch(job, block, "inkling-analysis/inkling")


@flow(name="inkling-stance", retries=2, retry_delay_seconds=600)
def sample(job: str, block: str):
    launch(job, block, "inkling-stance/inkling")


@flow(name="inkling-restore", retries=1, retry_delay_seconds=600)
def restore(job: str, block: str):
    launch(job, block, "inkling-restore/inkling")


def save(receipt):
    tmp = RECEIPT.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2))
    tmp.replace(RECEIPT)


def enroll(client):
    OUT.mkdir(parents=True, exist_ok=True)
    ids = {}
    deployments = {}
    for job, block in jobs():
        dep = deployment(job, block)
        if dep not in deployments:
            deployments[dep] = client.read_deployment_by_name(dep).id
        name = f"inkling-phase2-{job}-{block}"
        state = Paused(name=BILLING if job in PAID else WAIT, reschedule=True,
                       message="Waiting for OpenRouter release and inputs" if job in PAID else "Waiting for inputs")
        run = client.create_flow_run_from_deployment(
            deployments[dep], parameters=dict(job=job, block=block), name=name, tags=["inkling-phase2"],
            idempotency_key=name, state=state)
        ids[name] = str(run.id)
    if RECEIPT.exists():
        if json.loads(RECEIPT.read_text())["runs"] != ids:
            raise ValueError("Phase 2 run IDs changed")
    else:
        save({"runs": ids, "approved": False})
    print("Enrolled", len(ids), "phase 2 runs")


def funded():
    # Keep the API key and provider requests in the experiment environment.
    result = subprocess.run([str(PYTHON), "-m", "scripts.inkling_behavior", "balance", "all"], cwd=ROOT)
    return result.returncode == 0


def reconcile(client):
    if not RECEIPT.exists():
        return
    from prefect.client.schemas.filters import FlowRunFilter, FlowRunFilterId
    receipt = json.loads(RECEIPT.read_text())
    ids = [UUID(v) for v in receipt["runs"].values()]
    runs = client.read_flow_runs(flow_run_filter=FlowRunFilter(id=FlowRunFilterId(any_=ids)), limit=100)
    if len(runs) != len(ids):
        raise RuntimeError("Missing phase 2 flow run")
    from scripts.monitor_progress import reconcile_monitors
    reconcile_monitors(client, runs)
    completed = {(r.parameters["job"], r.parameters["block"]) for r in runs if r.state.is_completed()}
    credit = None
    for run in runs:
        if not run.state.is_paused() or run.state_name not in (WAIT, BILLING):
            continue
        job, block = run.parameters["job"], run.parameters["block"]
        if not ready(job, block, completed):
            continue
        if job in PAID:
            if not receipt["approved"]:
                continue
            if credit is None:
                credit = funded()
            if not credit:
                continue
        client.set_flow_run_state(run.id, Scheduled(), force=True)
        print("Released", run.name, run.id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["enroll", "approve-openrouter", "reconcile"])
    with get_client(sync_client=True) as client:
        command = parser.parse_args().command
        if command == "enroll":
            enroll(client)
        elif command == "approve-openrouter":
            receipt = json.loads(RECEIPT.read_text())
            save({**receipt, "approved": True})
        reconcile(client)
