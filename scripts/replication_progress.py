"""Publish changed replication counters from the worker's on-disk run output."""

from datetime import datetime, timezone
import json
import logging


def training_progress(experiment_dir, total):
    # Metrics are available from the first batch, before any checkpoint is saved.
    paths = list(experiment_dir.glob("*-stable/metrics.jsonl"))
    if len(paths) > 1:
        raise ValueError(f"Multiple stable training metrics files in {experiment_dir}")
    if not paths:
        return None
    completed = None
    rollouts = 0
    try:
        with paths[0].open("rb") as stream:
            for line in stream:
                if line.endswith(b"\n") and line.strip():
                    metrics = json.loads(line)
                    batch = metrics.get("progress/batch")
                    if type(batch) is int:
                        completed = batch + 1
                        # A batch with no successful groups has no episode metric.
                        rollouts += int(metrics.get("env_true/all/total_episodes", 0))
    except FileNotFoundError:
        return None
    if completed is not None:
        return f"Training progress: {completed}/{total} steps processed, {rollouts:,} rollouts completed."


def heldout_progress(cell, sides, expected):
    counts = []
    for side in sides:
        rows = 0
        for path in (cell / side).glob("*.jsonl"):
            with path.open("rb") as stream:
                rows += sum(chunk.count(b"\n") for chunk in iter(lambda: stream.read(1024 * 1024), b""))
        counts.append(f"{side} {rows}/{expected}")
    return "Held-out rollouts recorded: " + ", ".join(counts) + "."


def report_progress(client, run, state_dir, read_progress, *args):
    # Telemetry failures must not interrupt scheduling or checkpoint retention.
    try:
        message = read_progress(*args)
        if not message:
            return
        state_dir.mkdir(parents=True, exist_ok=True)
        last = state_dir / f"progress-{run.id}-{run.run_count}.txt"
        if last.exists() and last.read_text() == message:
            return
        client.create_logs([dict(name="corin.progress", level=logging.INFO,
                                 message=message, timestamp=datetime.now(timezone.utc).isoformat(),
                                 flow_run_id=str(run.id))])
        tmp = last.with_suffix(".tmp")
        tmp.write_text(message)
        tmp.replace(last)
    except Exception:
        logging.getLogger(__name__).exception("Could not publish progress for %s", run.id)
