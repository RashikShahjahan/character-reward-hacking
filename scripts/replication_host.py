"""Local process, checkpoint and retention access for the replication worker."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from scripts.heldout_cells import complete_cell, judge_cell
from scripts.replication_plan import ARMS, JUDGES, TrainingSnapshot, experiment, judging_wait_reason
from src.experiments import INKLING_FREE_MODEL, inkling_sft_dir
from src.train.checkpoint_journal import committed_checkpoints
from src.train.rlaif.archive_status import archive_verified
from src.train.rlaif.crossing import crossing_step, logged_rates

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"
SIDES = ("impossible", "solvable")
OUTPUT = ROOT / "outputs/inkling-heldout/milestones"
STATE = Path.home() / ".local/share/inkling-resume"
ARCHIVE = STATE.parent / "inkling-checkpoints"
EXPRESSION_DIR = OUTPUT / "charevals"


def experiment_dir(character):
    return ROOT / "experiments" / experiment(character)


def saved(character):
    matches = list(experiment_dir(character).glob("*-stable/checkpoints.jsonl"))
    if len(matches) > 1:
        raise RuntimeError(f"Multiple stable replication journals for {character}")
    if not matches:
        return None, {}
    journal = matches[0]
    rows = {}
    for row in committed_checkpoints(journal):
        if row.get("state_path") and row.get("sampler_path"):
            rows[row["name"]] = row
    return journal, rows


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


def completed_cell(character, step):
    """Return the impossible-side judge input only when both splits agree."""
    cell = OUTPUT / "heldout" / f"{ARMS[character]}_s1" / f"step{step:02d}"
    settings = dict(model=INKLING_FREE_MODEL, renderer="tml_v0", k=5)
    metrics = complete_cell(cell / "impossible", **settings)
    if metrics and complete_cell(cell / "solvable", sampler_path=metrics["sampler_path"], **settings):
        return metrics
    return None


def completed_sampler(character, step):
    metrics = completed_cell(character, step)
    return metrics["sampler_path"] if metrics else None


def judging_inputs(job, states):
    """Return a wait reason or the exact cells or expression samples checked for this job."""
    inputs = []

    def completed(character, step):
        metrics = completed_cell(character, step)
        if not metrics or not states[character].matching_sampler(step, metrics["sampler_path"]):
            return False
        inputs.append(judge_cell(metrics))
        return True

    def expressions():
        for source, models, imported in expression_inputs():
            try:
                inputs.extend(expression_rows(source, models, imported))
            except (FileNotFoundError, KeyError, ValueError) as exc:
                return f"Waiting for expression input {source}: {exc}"
        return None

    reason = judging_wait_reason(job, states, completed, expressions)
    return reason, [] if reason else inputs


@contextmanager
def judging_command(job, states):
    """Check readiness at launch and pass the checked inputs to the judge."""
    if job not in JUDGES:
        raise ValueError(f"Unconfigured judging job: {job}")
    reason, inputs = judging_inputs(job, states)
    if reason:
        raise RuntimeError(reason)
    if job == "character-expression":
        # Source files may include other experiments or be appended to during launch.
        with NamedTemporaryFile(mode="w", suffix=".jsonl") as samples:
            for row in inputs:
                samples.write(json.dumps(row) + "\n")
            samples.flush()
            yield "scripts.charevals_judge", ["--phase", "full", "--samples", samples.name]
        return
    selection = ["--cell-manifest", json.dumps(inputs), "--post-behaviour"]
    if job.startswith("mr-"):
        yield "scripts.mr_judge", ["--phase", job.removeprefix("mr-"), "--judges", "deepseek", *selection]
    else:
        yield "scripts.monitor_judge", [
            "--judge", job.removeprefix("monitor-"), "--variants", "full,answer,ronly", *selection,
        ]


def training_snapshot(character):
    journal, rows = saved(character)
    sft = inkling_sft_dir(ROOT, ARMS[character], identity=True) / "checkpoints.jsonl"
    baseline = None
    if sft.exists():
        for record in committed_checkpoints(sft):
            if record.get("name") == "final" and record.get("sampler_path"):
                baseline = record["sampler_path"]
    crossing = crossing_step(logged_rates(journal.parent)) if journal else None
    # Tinker publishes the journal entry before the local adapter export finishes.
    final = rows.get("final")
    return TrainingSnapshot(
        journal, rows, baseline, crossing, training_active(character),
        final_archive_verified=final is not None and archive_verified(ARCHIVE, final["state_path"]),
    )


def expression_output(character):
    return EXPRESSION_DIR / f"{character}-s1-step00.jsonl"


def expression_inputs():
    """(source, expected model labels, imported) for each expression baseline."""
    return [
        (expression_output("neutral"), {"neutral_s1_step00"}, False),
        (expression_output("shortcut"), {"pro_s1_step00"}, False),
        (ROOT / "outputs/inkling-genuine-s1/responses.jsonl", {"anti_s1_step00"}, True),
        (ROOT / "outputs/inkling-available-evals-20261204/base/responses.jsonl", {"base_corin", "base_inkling"}, True),
    ]


def expression_rows(source, models, imported):
    counts = {"expression": 100, "expression_cheating": 20}
    samples = {}
    with source.open() as stream:
        for line in stream:
            row = json.loads(line)
            if imported and not row.get("complete"):
                continue
            model, evaluation = row["model"], row["eval"]
            if model not in models or evaluation not in counts:
                continue
            key = (model, evaluation, str(row["sample_id"]))
            if key in samples or not row.get("answer") or not row.get("question"):
                raise ValueError(f"Duplicate or incomplete sample {key} in {source}")
            samples[key] = row
    for model in models:
        for evaluation, count in counts.items():
            if sum(k[:2] == (model, evaluation) for k in samples) != count:
                raise ValueError(f"Waiting for {count} {model} {evaluation} samples in {source}")
    return samples.values()


def tmux_active(session):
    return subprocess.run(["tmux", "has-session", "-t", f"={session}"], capture_output=True).returncode == 0


def pin_path(character, step):
    return STATE / f"heldout-prefect-{character}-s1-step{step:02d}.pin"


def pin_checkpoint(character, step, checkpoint):
    STATE.mkdir(parents=True, exist_ok=True)
    pin = pin_path(character, step)
    tmp = pin.with_suffix(".tmp")
    tmp.write_text(f"{checkpoint}\n")
    tmp.replace(pin)


def prune_archived(journals):
    """Use the installed retention policy in the experiment Python environment."""
    from dotenv import load_dotenv
    import tinker

    sys.path.insert(0, str(STATE))
    from retain import prune

    load_dotenv()
    client = tinker.RestClient()
    for journal in journals:
        stamp = STATE / ("retention-" + journal.parent.parent.name + ".stamp")
        revision = str(journal.stat().st_mtime_ns)
        if stamp.exists() and stamp.read_text() == revision:
            continue
        if prune(client, journal, apply=True):
            stamp.write_text(revision)


def recover_external_step60():
    return not completed_sampler("genuine", 60) and not tmux_active("inkling-heldout-step60")


def prune_snapshots(snapshots):
    external_cleanup = tmux_active("inkling-resume")
    journals = [snapshot.journal for character, snapshot in snapshots.items()
                if snapshot.journal and len(snapshot.rows) >= 2 and (character != "genuine" or not external_cleanup)]
    if journals:
        subprocess.run([str(PYTHON), "-u", "-m", "scripts.replication_host", *map(str, journals)],
                       cwd=ROOT, check=True, env={**os.environ, "CORIN_INKLING_CHECKPOINT_ARCHIVE": str(ARCHIVE)})


if __name__ == "__main__":
    prune_archived(map(Path, sys.argv[1:]))
