"""Queue each analysis phase once. The existing screen timer releases jobs as dependencies finish."""
import argparse
import json
import os
import subprocess
from uuid import UUID

from prefect import flow
from prefect.client.orchestration import get_client
from prefect.states import Paused, Scheduled

from scripts.inkling_behavior import (
    ARMS, BASE, BLOCKS, EXTENSION_BLOCKS, EXTENSION_OUT, OUT, cells, is_extension, stance_checkpoint,
)
from scripts.prefect_flows import PYTHON, ROOT

PAID = ("monitor", "mr", "stance")
WAIT = "WaitingForInputs"
BILLING = "WaitingForOpenRouter"


def receipt_path(extension):
    return (EXTENSION_OUT if extension else OUT) / "prefect.json"


def jobs(extension=False):
    for block in (EXTENSION_BLOCKS if extension else BLOCKS):
        for job in ("behavior", "monitor", "mr"):
            yield job, block
    scopes = [(2, 90), (3, 90)] if extension else [(1, 0), (2, 60), (3, 60), (1, 60)]
    for seed, step in scopes:
        for char in ARMS.values():
            for job in ("sample", "stance"):
                yield job, f"{char}_s{seed}-{step:02d}"
    for job in ("compare", "report"):
        yield job, "all90" if extension else "all"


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
        return all(("behavior", key) in completed for key in (EXTENSION_BLOCKS if is_extension(block) else BLOCKS))
    if job == "report":
        return set(jobs(is_extension(block))) - {("report", block)} <= completed
    raise ValueError(job)


def launch(job, block, expected):
    extension = is_extension(block)
    if (job, block) not in set(jobs(extension)) or deployment(job, block) != expected:
        raise ValueError("Invalid job or worker")
    if job in PAID and not json.loads(receipt_path(extension).read_text())["approved"]:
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


def save(receipt, extension):
    path = receipt_path(extension)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2))
    tmp.replace(path)


def enroll(client, extension=False):
    phase = "phase3" if extension else "phase2"
    path = receipt_path(extension)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = {}
    deployments = {}
    for job, block in jobs(extension):
        dep = deployment(job, block)
        if dep not in deployments:
            deployments[dep] = client.read_deployment_by_name(dep).id
        name = f"inkling-{phase}-{job}-{block}"
        state = Paused(name=BILLING if job in PAID else WAIT, reschedule=True,
                       message="Waiting for OpenRouter release and inputs" if job in PAID else "Waiting for inputs")
        run = client.create_flow_run_from_deployment(
            deployments[dep], parameters=dict(job=job, block=block), name=name, tags=[f"inkling-{phase}"],
            idempotency_key=name, state=state)
        ids[name] = str(run.id)
    if path.exists():
        if json.loads(path.read_text())["runs"] != ids:
            raise ValueError(f"{phase} run IDs changed")
    else:
        save({"runs": ids, "approved": False}, extension)
    print("Enrolled", len(ids), phase, "runs")


def funded(minimum=0):
    # Keep the API key and provider requests in the experiment environment.
    result = subprocess.run([str(PYTHON), "-m", "scripts.inkling_behavior", "balance", "all",
                             "--minimum-credit", str(minimum)], cwd=ROOT)
    return result.returncode == 0


def reconcile(client, extension=False):
    if not receipt_path(extension).exists():
        return
    from prefect.client.schemas.filters import FlowRunFilter, FlowRunFilterId
    receipt = json.loads(receipt_path(extension).read_text())
    ids = [UUID(v) for v in receipt["runs"].values()]
    runs = client.read_flow_runs(flow_run_filter=FlowRunFilter(id=FlowRunFilterId(any_=ids)), limit=100)
    if len(runs) != len(ids):
        raise RuntimeError("Missing analysis flow run")
    if not extension:
        from scripts.monitor_progress import reconcile_monitors
        reconcile_monitors(client, runs)
    completed = {(r.parameters["job"], r.parameters["block"]) for r in runs if r.state.is_completed()}
    # Serialize extension judging so simultaneous jobs cannot claim the same balance.
    busy = extension and any(r.parameters["job"] in PAID and
                             (r.state.is_running() or r.state.is_pending() or r.state.is_scheduled())
                             for r in runs)
    credit = {}
    runs.sort(key=lambda r: r.parameters["job"] != "stance")
    for run in runs:
        if not run.state.is_paused() or run.state_name not in (WAIT, BILLING):
            continue
        job, block = run.parameters["job"], run.parameters["block"]
        if not ready(job, block, completed):
            continue
        if job in PAID:
            if not receipt["approved"] or busy:
                continue
            minimum = (0.10 if job == "stance" else 3.0) if extension else 0
            if minimum not in credit:
                credit[minimum] = funded(minimum)
            if not credit[minimum]:
                continue
            busy = extension
        client.set_flow_run_state(run.id, Scheduled(), force=True)
        print("Released", run.name, run.id)
    if extension:
        for seed in (2, 3):
            for arm, char in ARMS.items():
                if (("sample", f"{char}_s{seed}-90") in completed
                        and not (EXTENSION_OUT / f"retained-{arm}-s{seed}").exists()):
                    subprocess.run([str(PYTHON), "-m", "scripts.extension_retention", arm, str(seed)],
                                   cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["enroll", "approve-openrouter", "reconcile"])
    parser.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    extension = args.extension
    with get_client(sync_client=True) as client:
        command = args.command
        if command == "enroll":
            enroll(client, extension)
        elif command == "approve-openrouter":
            receipt = json.loads(receipt_path(extension).read_text())
            save({**receipt, "approved": True}, extension)
        reconcile(client, extension)
