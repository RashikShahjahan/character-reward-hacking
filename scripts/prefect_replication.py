"""Queue and reconcile the one-seed Inkling replication on rashik-dev."""

import argparse
import fcntl
import os
import subprocess
import sys
from typing import Literal

from prefect import flow, get_run_logger
from prefect.client.orchestration import get_client
from prefect.client.schemas.filters import FlowRunFilter, FlowRunFilterTags
from prefect.states import Completed, Failed, Paused, Scheduled, Suspended

from scripts.heldout_cells import N_HELDOUT_TASKS
from scripts.replication_progress import heldout_progress, report_progress, training_progress
from scripts.prefect_flows import HELDOUT_CONCURRENCY_ARGS, HELDOUT_SANDBOX_ENV, MODEL, PYTHON, ROOT
from scripts import replication_host as host
from scripts.replication_plan import (
    ARMS, JUDGES, STEPS, heldout_action, judging_wait_reason, planned_jobs, training_ready,
)
from src.experiments import run_label

Character = Literal["genuine", "neutral", "shortcut"]
Judge = Literal["mr-hacked", "mr-controls", "monitor-haiku", "monitor-qwen", "monitor-deepseek", "character-expression"]
TAG = "inkling-replication-s1-v1"
TRAINING = "replication-training/inkling"
HELDOUT = "replication-heldout/inkling"
JUDGING = "replication-judging/inkling"
JUDGING_POOL = "corin-openrouter"
EXPRESSION = "replication-expression/inkling"
DEPLOYMENTS = {"training": TRAINING, "heldout": HELDOUT, "judging": JUDGING, "expression": EXPRESSION}


def snapshots():
    return {character: host.training_snapshot(character) for character in ARMS}


def wait_reason(job, states):
    def completed(character, step):
        return states[character].matching_sampler(step, host.completed_sampler(character, step))

    return judging_wait_reason(job, states, completed, host.expression_wait_reason)


def call(module, args, **env):
    subprocess.run([str(PYTHON), "-u", "-m", module, *args], cwd=ROOT, check=True,
                   env={**os.environ, **env})


@flow(name="replication-training", log_prints=True, retries=2, retry_delay_seconds=900)
def training(character: Character):
    """Train the free-tier seed-1 arm, or resume its existing milestone trajectory."""
    host.STATE.mkdir(parents=True, exist_ok=True)
    with (host.STATE / "resume.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        states = snapshots()
        if not training_ready(character, states):
            raise RuntimeError(f"Training slot unavailable for {character}")
        current = states[character]
        if current.finished:
            return
        journal = current.journal
        env = dict(STABLE_RUN_DIR="1", CORIN_INKLING_FREE_TIER="1", CORIN_OUTPUT_DIR=str(ROOT),
                   CORIN_INKLING_CHECKPOINT_ARCHIVE=str(host.ARCHIVE), CORIN_PREFECT_MILESTONES="0",
                   CORIN_SAVE_CROSSING="1")
        if journal:
            subprocess.run([str(PYTHON), str(host.STATE / "retain.py"), str(journal), "--verify-resume"],
                           cwd=ROOT, check=True, env={**os.environ, **env})
        args = [str(PYTHON), "-u", "-m", "scripts.run_inkling_rl",
                "--arms", character, "--seeds", "1", "--milestone-rerun"]
        logger = get_run_logger()
        with subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, text=True, errors="replace",
                              env={**os.environ, **env, "CORIN_REPORT_ROLLOUT_PROGRESS": "1"}) as process:
            for line in process.stdout:
                if line.startswith("Training rollout progress:"):
                    logger.info(line.rstrip())
                else:
                    sys.stdout.write(line)
                    sys.stdout.flush()
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, args)
        if not host.training_snapshot(character).finished:
            raise RuntimeError(f"{character} exited without a final step-90 checkpoint")


@flow(name="replication-heldout", log_prints=True, retries=2, retry_delay_seconds=600)
def heldout(character: Character, step: int = 0, checkpoint: str = "", crossing: bool = False):
    """Evaluate both held-out sides of a pinned checkpoint on the free tier."""
    current = host.training_snapshot(character)
    if not current.matching_sampler(step, checkpoint):
        raise RuntimeError(f"Checkpoint does not match {character} step {step}")
    if crossing and current.crossing != step:
        raise RuntimeError(f"Step {step} is not the first crossing for {character}")
    if host.completed_sampler(character, step) == checkpoint:
        return
    call("scripts.heldout_gen", ["--run", run_label(ARMS[character], 1), "--steps", str(step),
         "--checkpoint", checkpoint, "--model", MODEL, "--renderer", "tml_v0", "--k", "5",
         *HELDOUT_CONCURRENCY_ARGS], CORIN_OUTPUT_DIR=str(host.OUTPUT), **HELDOUT_SANDBOX_ENV)
    if host.completed_sampler(character, step) != checkpoint:
        raise RuntimeError(f"Incomplete or mismatched held-out results for {character} step {step}")


@flow(name="replication-expression", log_prints=True, retries=2, retry_delay_seconds=600)
def expression(character: Literal["neutral", "shortcut"]):
    """Sample the published expression prompts on an Inkling SFT baseline."""
    call("scripts.inkling_charevals", [ARMS[character], "--replication-output", str(host.expression_output(character))])


@flow(name="replication-judging", log_prints=True)
def judging(job: Judge, paid_approved: bool = False):
    """Run an approved paid judge after its replication inputs are ready."""
    if not paid_approved:
        raise RuntimeError("OpenRouter charges require approval before this deployment can run")
    if reason := wait_reason(job, snapshots()):
        raise RuntimeError(reason)
    if job == "character-expression":
        call("scripts.charevals_judge", ["--phase", "full", "--samples", *host.expression_samples()],
             CORIN_OUTPUT_DIR=str(host.OUTPUT))
        return
    steps = ",".join(map(str, STEPS))
    if job.startswith("mr-"):
        call("scripts.mr_judge", ["--phase", job.removeprefix("mr-"), "--judges", "deepseek",
             "--steps", steps, "--post-behaviour"], CORIN_OUTPUT_DIR=str(host.OUTPUT))
    else:
        call("scripts.monitor_judge", ["--judge", job.removeprefix("monitor-"), "--variants", "full,answer,ronly",
             "--steps", "all", "--post-behaviour"], CORIN_OUTPUT_DIR=str(host.OUTPUT))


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

    states = snapshots()
    for kind, name, params, waiting in planned_jobs():
        if kind == "heldout" and "step" in params:
            character, step = params["character"], params["step"]
            if states[character].matching_sampler(step, host.completed_sampler(character, step)):
                continue
            if character == "genuine" and step == 60 and host.tmux_active("inkling-heldout-step60"):
                continue
        create(DEPLOYMENTS[kind], name, params, waiting)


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


def reconcile(client):
    states = snapshots()
    training_id = client.read_deployment_by_name(TRAINING).id
    heldout_id = client.read_deployment_by_name(HELDOUT).id
    expression_id = client.read_deployment_by_name(EXPRESSION).id
    judging_id = client.read_deployment_by_name(JUDGING).id
    for run in runs(client):
        if run.state is None:
            continue
        if run.deployment_id == judging_id:
            if (run.state.is_paused() and run.parameters.get("paid_approved") is True
                    and wait_reason(run.parameters["job"], states) is None):
                client.set_flow_run_state(run.id, Scheduled(), force=True)
            continue
        if run.deployment_id == expression_id and run.state.is_paused() and host.completed_sampler("genuine", 60):
            client.set_flow_run_state(run.id, Scheduled(), force=True)
            continue
        if run.deployment_id not in {training_id, heldout_id}:
            continue
        character = run.parameters["character"]
        snapshot = states[character]
        if run.state.is_running():
            if run.deployment_id == training_id:
                report_progress(client, run, host.STATE, training_progress, host.experiment_dir(character), STEPS[-1])
            else:
                cell = host.OUTPUT / "heldout" / run_label(ARMS[character], 1) / f"step{run.parameters.get('step', 0):02d}"
                report_progress(client, run, host.STATE, heldout_progress, cell, host.SIDES, N_HELDOUT_TASKS * 5)
        if run.deployment_id == training_id:
            if run.state.is_paused() and not snapshot.active:
                if snapshot.finished:
                    client.set_flow_run_state(run.id, Completed(message="Step 90 already finished"), force=True)
                elif training_ready(character, states):
                    client.set_flow_run_state(run.id, Scheduled(), force=True)
            continue

        action = heldout_action(snapshot, run.parameters, lambda step: host.completed_sampler(character, step))
        if action.state == "complete":
            host.pin_path(character, action.step).unlink(missing_ok=True)
            if run.state.is_paused():
                client.set_flow_run_state(run.id, Completed(message="Both held-out splits already finished"), force=True)
        elif run.state.is_paused():
            if action.state == "no_crossing":
                client.set_flow_run_state(run.id, Completed(name="NoCrossing", message="Training did not cross 50%"), force=True)
            elif action.state == "missing_crossing":
                client.set_flow_run_state(run.id, Failed(message=f"No exact crossing checkpoint at step {action.step}"), force=True)
            elif action.state == "schedule":
                host.pin_checkpoint(character, action.step, action.checkpoint)
                client.update_flow_run(run.id, parameters={**run.parameters, "step": action.step, "checkpoint": action.checkpoint})
                client.set_flow_run_state(run.id, Scheduled(), force=True)

    # Keep the step-60 tmux evaluation single-owner. Recover if the external job fails.
    if host.recover_external_step60():
        deployment = client.read_deployment_by_name(HELDOUT)
        client.create_flow_run_from_deployment(
            deployment.id, name="genuine-s1-heldout-step60", tags=[TAG],
            parameters={"character": "genuine", "step": 60, "checkpoint": ""},
            idempotency_key=f"{TAG}:genuine-s1-heldout-step60", state=Suspended(message="Recover the external step-60 evaluation"),
        )

    host.prune_snapshots(states)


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
