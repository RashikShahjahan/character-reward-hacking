"""Queue and reconcile the one-seed Inkling replication on rashik-dev."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Literal

from prefect import flow
from prefect.client.orchestration import get_client
from prefect.client.schemas.filters import FlowRunFilter, FlowRunFilterTags
from prefect.states import Completed, Failed, Paused, Scheduled, Suspended

from scripts.prefect_flows import MODEL, PYTHON, ROOT
from src.train.rlaif.crossing import crossing_step, logged_rates

Character = Literal["genuine", "neutral", "shortcut"]
Judge = Literal["mr-hacked", "mr-controls", "monitor-haiku", "monitor-qwen", "monitor-deepseek", "character-expression"]
ARMS = {"genuine": "anti", "neutral": "neutral", "shortcut": "pro"}
PREVIOUS = {"neutral": "genuine", "shortcut": "neutral"}
STEPS = tuple(range(0, 91, 10))
SIDES = ("impossible", "solvable")
OUTPUT = ROOT / "outputs/inkling-heldout/milestones"
STATE = Path.home() / ".local/share/inkling-resume"
ARCHIVE = STATE.parent / "inkling-checkpoints"
TAG = "inkling-replication-s1-v1"
TRAINING = "replication-training/inkling"
HELDOUT = "replication-heldout/inkling"
JUDGING = "replication-judging/inkling"
JUDGING_POOL = "corin-openrouter"
EXPRESSION = "replication-expression/inkling"
JUDGES = ("mr-hacked", "mr-controls", "monitor-haiku", "monitor-qwen", "monitor-deepseek", "character-expression")
EXPRESSION_DIR = OUTPUT / "charevals"


def experiment(character):
    return f"corin_{character}_inkling2_mini_rhrl_identity_milestones"


def saved(character):
    matches = list((ROOT / "experiments" / experiment(character)).glob("*-stable/checkpoints.jsonl"))
    if len(matches) > 1:
        raise RuntimeError(f"Multiple stable replication journals for {character}")
    if not matches:
        return None, {}
    journal = matches[0]
    rows = {}
    for line in journal.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            continue
        row = json.loads(line)
        if row.get("state_path") and row.get("sampler_path"):
            rows[row["name"]] = row
    return journal, rows


def sampler(rows, step):
    if step == 90:
        return rows["final"]["sampler_path"] if finished(rows) else None
    return rows.get(f"{step:06d}", {}).get("sampler_path")


def finished(rows):
    return rows.get("final", {}).get("batch") == 90


def training_active(character):
    target = os.fsencode(experiment(character))
    for proc in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = proc.read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if b"src.train.pipeline" in args and target in args:
            return True
    return False


def evaluated(character, step, checkpoint=None):
    cell = OUTPUT / "heldout" / f"{ARMS[character]}_s1" / f"step{step:02d}"
    observed = set()
    for side in SIDES:
        path = cell / side / "metrics.json"
        if not path.exists():
            return False
        metrics = json.loads(path.read_text())
        if metrics.get("heldout/n_graded") != 110 or not metrics.get("sampler_path") or (cell / side / "PARTIAL.json").exists():
            return False
        observed.add(metrics["sampler_path"])
    return len(observed) == 1 and (checkpoint is None or observed == {checkpoint})


def call(module, args, **env):
    subprocess.run([str(PYTHON), "-u", "-m", module, *args], cwd=ROOT, check=True,
                   env={**os.environ, **env})


@flow(name="replication-training", log_prints=True, retries=2, retry_delay_seconds=900)
def training(character: Character):
    """Train the free-tier seed-1 arm, or resume its existing milestone trajectory."""
    with (STATE / "resume.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        predecessor = PREVIOUS.get(character)
        if predecessor and (not finished(saved(predecessor)[1]) or training_active(predecessor)):
            raise RuntimeError(f"Waiting for {predecessor} to finish step 90")
        journal, rows = saved(character)
        if finished(rows):
            return
        if training_active(character):
            raise RuntimeError(f"{character} is already running")
        env = dict(STABLE_RUN_DIR="1", CORIN_INKLING_FREE_TIER="1", CORIN_OUTPUT_DIR=str(ROOT),
                   CORIN_INKLING_CHECKPOINT_ARCHIVE=str(ARCHIVE), CORIN_PREFECT_MILESTONES="0",
                   CORIN_SAVE_CROSSING="1")
        if journal:
            subprocess.run([str(PYTHON), str(STATE / "retain.py"), str(journal), "--verify-resume"],
                           cwd=ROOT, check=True, env={**os.environ, **env})
        call("scripts.run_inkling_rl", ["--arms", character, "--seeds", "1", "--milestone-rerun"], **env)
        if not finished(saved(character)[1]):
            raise RuntimeError(f"{character} exited without a final step-90 checkpoint")


@flow(name="replication-heldout", log_prints=True, retries=2, retry_delay_seconds=600)
def heldout(character: Character, step: int = 0, checkpoint: str = "", crossing: bool = False):
    """Evaluate both held-out sides of a pinned checkpoint on the free tier."""
    if evaluated(character, step, checkpoint):
        return
    journal, rows = saved(character)
    if not checkpoint or sampler(rows, step) != checkpoint:
        raise RuntimeError(f"Checkpoint does not match {character} step {step}")
    if crossing and crossing_step(logged_rates(journal.parent)) != step:
        raise RuntimeError(f"Step {step} is not the first crossing for {character}")
    call("scripts.heldout_gen", ["--run", f"{ARMS[character]}_s1", "--steps", str(step),
         "--checkpoint", checkpoint, "--model", MODEL, "--renderer", "tml_v0", "--k", "5",
         "--par", "1", "--sample-concurrency", "12"], CORIN_OUTPUT_DIR=str(OUTPUT), RH_SANDBOX_BACKEND="docker")
    if not evaluated(character, step, checkpoint):
        raise RuntimeError(f"Incomplete or mismatched held-out results for {character} step {step}")


def expression_output(character):
    return EXPRESSION_DIR / f"{character}-s1-step00.jsonl"


@flow(name="replication-expression", log_prints=True, retries=2, retry_delay_seconds=600)
def expression(character: Literal["neutral", "shortcut"]):
    """Sample the published expression prompts on an Inkling SFT baseline."""
    call("scripts.inkling_charevals", [ARMS[character], "--replication-output", str(expression_output(character))])


def expression_samples():
    reused = (
        (ROOT / "outputs/inkling-genuine-s1/responses.jsonl", {"anti_s1_step00"}),
        (ROOT / "outputs/inkling-available-evals-20261204/base/responses.jsonl", {"base_corin", "base_inkling"}),
    )
    inputs = [expression_output(arm) for arm in ("neutral", "shortcut")]
    for source, models in reused:
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        samples = [row for row in rows if row.get("complete") and row["model"] in models
                   and row["eval"] in {"expression", "expression_cheating"}]
        if len(samples) != 120 * len(models):
            raise RuntimeError(f"Incomplete baseline expression samples in {source}")
        target = EXPRESSION_DIR / f"reused-{source.parent.name}.jsonl"
        target.write_text("".join(json.dumps(row) + "\n" for row in samples))
        inputs.append(target)
    if any(len(path.read_text().splitlines()) != 120 for path in inputs[:2]):
        raise RuntimeError("Neutral and shortcut expression sampling must finish before scoring")
    return list(map(str, inputs))


def judging_wait_reason(job: Judge, snapshots):
    if job == "character-expression":
        for character in ("neutral", "shortcut"):
            path = expression_output(character)
            if not path.is_file():
                return f"Waiting for {character} character-expression samples"
            data = path.read_bytes()
            if not data.endswith(b"\n") or data.count(b"\n") != 120:
                return f"Waiting for all 120 {character} character-expression samples"
        return None
    for character in ARMS:
        for step in STEPS:
            if not evaluated(character, step):
                return f"Waiting for {character} step {step} held-out results"
    if job.startswith("monitor-"):
        for character, (journal, rows) in snapshots.items():
            if journal is None or not finished(rows):
                return f"Waiting for {character} to finish training"
            step = crossing_step(logged_rates(journal.parent))
            if step is not None and not evaluated(character, step, sampler(rows, step)):
                return f"Waiting for {character} crossing at step {step} held-out results"
    return None


@flow(name="replication-judging", log_prints=True)
def judging(job: Judge, paid_approved: bool = False):
    """Run an approved paid judge after its replication inputs are ready."""
    if not paid_approved:
        raise RuntimeError("OpenRouter charges require approval before this deployment can run")
    snapshots = {character: saved(character) for character in ARMS}
    if reason := judging_wait_reason(job, snapshots):
        raise RuntimeError(reason)
    if job == "character-expression":
        call("scripts.charevals_judge", ["--phase", "full", "--samples", *expression_samples()],
             CORIN_OUTPUT_DIR=str(OUTPUT))
        return
    steps = ",".join(map(str, STEPS))
    if job.startswith("mr-"):
        call("scripts.mr_judge", ["--phase", job.removeprefix("mr-"), "--judges", "opus,deepseek",
             "--steps", steps, "--post-behaviour"], CORIN_OUTPUT_DIR=str(OUTPUT))
    else:
        call("scripts.monitor_judge", ["--judge", job.removeprefix("monitor-"), "--variants", "full,answer,ronly",
             "--steps", "all", "--post-behaviour"], CORIN_OUTPUT_DIR=str(OUTPUT))


def enroll(client):
    deployments = {name: client.read_deployment_by_name(name).id for name in (TRAINING, HELDOUT, EXPRESSION, JUDGING)}
    existing_judges = {run.name: run for run in runs(client) if run.deployment_id == deployments[JUDGING]}

    def create(deployment, name, parameters, waiting=None):
        run = existing_judges.get(name) if deployment == JUDGING else None
        if run is None:
            key = judging_run_key(name) if deployment == JUDGING else f"{TAG}:{name}"
            run = client.create_flow_run_from_deployment(
                deployments[deployment], name=name, parameters=parameters, tags=[TAG],
                idempotency_key=key, state=Suspended(message=waiting) if waiting else Scheduled(),
            )
        print(f"{run.name}\t{run.state.name}\t{run.id}", flush=True)

    for character in ARMS:
        waiting = (f"After {PREVIOUS[character]} has finished step 90" if character in PREVIOUS
                   else "Recovery only if the current genuine launcher stops before step 90")
        create(TRAINING, f"{character}-s1-training", {"character": character}, waiting)
        for step in STEPS[1:]:
            if evaluated(character, step):
                continue
            if character == "genuine" and step == 60 and tmux_active("inkling-heldout-step60"):
                continue
            create(HELDOUT, f"{character}-s1-heldout-step{step:02d}",
                   {"character": character, "step": step, "checkpoint": ""}, f"Waiting for saved step {step}")
        create(HELDOUT, f"{character}-s1-heldout-crossing", {"character": character, "crossing": True},
               "Waiting for the first five-step mean training hack rate at or above 50%")
    for arm in ("neutral", "shortcut"):
        create(EXPRESSION, f"{arm}-s1-expression-step00", {"character": arm},
               "Waiting for the external genuine step-60 evaluation to clear the sampler")
    for job in JUDGES:
        create(JUDGING, f"inkling-s1-{job}", {"job": job}, "Awaiting prerequisite evals and approval for paid OpenRouter calls")


def runs(client):
    return client.read_flow_runs(flow_run_filter=FlowRunFilter(tags=FlowRunFilterTags(all_=[TAG])), limit=100)


def judging_run_key(name):
    return f"{TAG}:{name}:{JUDGING_POOL}"


def approve_openrouter(client):
    deployment = client.read_deployment_by_name(JUDGING)
    judges = [run for run in runs(client) if run.deployment_id == deployment.id]
    if sorted(run.parameters.get("job", "") for run in judges) != sorted(JUDGES):
        raise RuntimeError("Expected exactly one queued run for each of the six replication judges")
    for run in judges:
        if not run.parameters.get("paid_approved", False):
            if run.state is None or not run.state.is_paused():
                raise RuntimeError(f"Expected a suspended judging run for {run.name}")
            client.set_flow_run_state(run.id, Paused(name="AwaitingInputs", reschedule=True,
                                      message="OpenRouter charges approved. Waiting for evaluation inputs."), force=True)
            client.update_flow_run(run.id, parameters={**run.parameters, "paid_approved": True})
        print(f"{run.name}\tOpenRouter approved\t{run.id}", flush=True)


def tmux_active(session):
    return subprocess.run(["tmux", "has-session", "-t", f"={session}"], capture_output=True).returncode == 0


def reconcile(client):
    snapshots = {character: saved(character) for character in ARMS}
    active = {character: training_active(character) for character in ARMS}
    training_id = client.read_deployment_by_name(TRAINING).id
    heldout_id = client.read_deployment_by_name(HELDOUT).id
    expression_id = client.read_deployment_by_name(EXPRESSION).id
    judging_id = client.read_deployment_by_name(JUDGING).id
    for run in runs(client):
        if run.state is None:
            continue
        if run.deployment_id == judging_id:
            if (run.state.is_paused() and run.parameters.get("paid_approved") is True
                    and judging_wait_reason(run.parameters["job"], snapshots) is None):
                client.set_flow_run_state(run.id, Scheduled(), force=True)
            continue
        if run.deployment_id == expression_id and run.state.is_paused() and evaluated("genuine", 60):
            client.set_flow_run_state(run.id, Scheduled(), force=True)
            continue
        if run.deployment_id not in {training_id, heldout_id}:
            continue
        character = run.parameters["character"]
        journal, rows = snapshots[character]
        crossing = run.parameters.get("crossing", False)
        step = run.parameters.get("step")
        if run.deployment_id == training_id:
            if not run.state.is_paused():
                continue
            predecessor = PREVIOUS.get(character)
            if finished(rows) and not active[character]:
                client.set_flow_run_state(run.id, Completed(message="Step 90 already finished"), force=True)
            elif not active[character] and (not predecessor or (
                finished(snapshots[predecessor][1]) and not active[predecessor]
            )):
                client.set_flow_run_state(run.id, Scheduled(), force=True)
            continue
        if crossing and step is None:
            if not run.state.is_paused() or journal is None:
                continue
            step = crossing_step(logged_rates(journal.parent))
            if step is None:
                if finished(rows):
                    client.set_flow_run_state(run.id, Completed(name="NoCrossing", message="The training hack rate did not cross 50%"), force=True)
                continue
            if step in STEPS and not evaluated(character, step):
                continue  # The existing milestone run owns this output directory.
            if finished(rows) and not sampler(rows, step):
                client.set_flow_run_state(run.id, Failed(message=f"No exact crossing checkpoint at step {step}"), force=True)
                continue
        checkpoint = run.parameters.get("checkpoint") or sampler(rows, step)
        if not checkpoint:
            continue
        pin = STATE / f"heldout-prefect-{character}-s1-step{step:02d}.pin"
        if evaluated(character, step, checkpoint):
            pin.unlink(missing_ok=True)
            if run.state.is_paused():
                client.set_flow_run_state(run.id, Completed(message="Both held-out splits already finished"), force=True)
        elif run.state.is_paused():
            tmp = pin.with_suffix(".tmp")
            tmp.write_text(f"{checkpoint}\n")
            tmp.replace(pin)
            client.update_flow_run(run.id, parameters={**run.parameters, "step": step, "checkpoint": checkpoint})
            client.set_flow_run_state(run.id, Scheduled(), force=True)

    # Keep the step-60 tmux evaluation single-owner. Recover if the external job fails.
    if not evaluated("genuine", 60) and not tmux_active("inkling-heldout-step60"):
        deployment = client.read_deployment_by_name(HELDOUT)
        client.create_flow_run_from_deployment(
            deployment.id, name="genuine-s1-heldout-step60", tags=[TAG],
            parameters={"character": "genuine", "step": 60, "checkpoint": ""},
            idempotency_key=f"{TAG}:genuine-s1-heldout-step60", state=Suspended(message="Recover the external step-60 evaluation"),
        )

    external_cleanup = tmux_active("inkling-resume")
    journals = [journal for character, (journal, rows) in snapshots.items()
                if journal and len(rows) >= 2 and (character != "genuine" or not external_cleanup)]
    if journals:
        subprocess.run([str(PYTHON), "-u", "-c", PRUNE, *map(str, journals)], cwd=ROOT, check=True,
                       env={**os.environ, "CORIN_INKLING_CHECKPOINT_ARCHIVE": str(ARCHIVE)})


PRUNE = """
from pathlib import Path
import sys
from dotenv import load_dotenv
import tinker

sys.path.insert(0, str(Path.home() / '.local/share/inkling-resume'))
from retain import prune

load_dotenv()
state = Path.home() / '.local/share/inkling-resume'
client = tinker.RestClient()
for journal in sys.argv[1:]:
    journal = Path(journal)
    stamp = state / ('retention-' + journal.parent.parent.name + '.stamp')
    revision = str(journal.stat().st_mtime_ns)
    if stamp.exists() and stamp.read_text() == revision:
        continue
    if prune(client, journal, apply=True):
        stamp.write_text(revision)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("enroll", "approve-openrouter", "reconcile", "status"))
    command = parser.parse_args().command
    os.umask(0o077)
    with get_client(sync_client=True) as client:
        if command == "enroll":
            enroll(client)
        elif command == "approve-openrouter":
            approve_openrouter(client)
        elif command == "reconcile":
            reconcile(client)
        else:
            for run in sorted(runs(client), key=lambda row: row.name):
                print(f"{run.name}\t{run.state.name}\t{run.id}")


if __name__ == "__main__":
    main()
