"""Submit evaluations from opted-in Inkling checkpoint journals."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

from src.experiments import ARM_CHARACTERS


def reconcile(experiments: Path, submit):
    """Replay saved milestones. Prefect deduplicates a retry after a lost response."""
    for receipts in sorted(experiments.glob("*/*/.prefect-milestones")):
        run = receipts.parent
        match = re.fullmatch(r"corin_(genuine|neutral|shortcut)_inkling2_mini_rhrl"
                             r"(?:_seed([23]))?_identity(?:_milestones)?", run.parent.name)
        journal = run / "checkpoints.jsonl"
        if not match or not journal.is_file():
            continue
        arm, seed = ARM_CHARACTERS[match[1]], int(match[2] or 1)
        with journal.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # writer has not committed the last record
                row = json.loads(line)
                checkpoint, step = row.get("sampler_path"), row.get("batch")
                if not checkpoint or not isinstance(step, int) or step <= 0:
                    continue
                if step % 10 and row["name"] != "final":
                    continue
                digest = hashlib.sha256(checkpoint.encode()).hexdigest()
                receipt = receipts / f"{step}-{digest}"
                if not receipt.exists():
                    result = submit(arm, seed, step, checkpoint)
                    receipt.touch()
                    print(f"Queued {arm} seed {seed} step {step} as {result.id}", flush=True)


if __name__ == "__main__":
    from scripts.prefect_flows import ROOT, submit_checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path,
                        default=Path(os.environ.get("CORIN_OUTPUT_DIR") or ROOT) / "experiments")
    reconcile(parser.parse_args().experiments, submit_checkpoint)
