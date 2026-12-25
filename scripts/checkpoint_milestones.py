"""Submit evaluations from opted-in Inkling checkpoint journals."""

import argparse
import hashlib
import os
from pathlib import Path
import re

from src.experiments import ARM_CHARACTERS
from src.train.checkpoint_journal import committed_checkpoints


def pending_milestones(journal: Path, receipts: Path, *, per_sampler: bool):
    """Keep the first eligible sampler for each step of this append-only run."""
    choices = {}
    for row in committed_checkpoints(journal):
        checkpoint, step = row.get("sampler_path"), row.get("batch")
        if not checkpoint or type(step) is not int or step <= 0:
            continue
        if step % 10 and row.get("name") != "final":
            continue
        digest = hashlib.sha256(checkpoint.encode()).hexdigest()
        receipt = receipts / f"{step}-{digest}"
        key = (step, checkpoint if per_sampler else None)
        # An older worker may have already submitted the other sampler at this step.
        if receipt.exists():
            choices[key] = None
        else:
            choices.setdefault(key, (step, checkpoint, receipt))
    return (choice for choice in choices.values() if choice is not None)


def reconcile(experiments: Path, submit, *, per_sampler: bool = False):
    """Replay saved milestones. Prefect deduplicates a retry after a lost response."""
    for receipts in sorted(experiments.glob("*/*/.prefect-milestones")):
        run = receipts.parent
        match = re.fullmatch(r"corin_(genuine|neutral|shortcut)_inkling2_mini_rhrl"
                             r"(?:_seed([23]))?_identity(?:_milestones)?", run.parent.name)
        journal = run / "checkpoints.jsonl"
        if not match or not journal.is_file():
            continue
        arm, seed = ARM_CHARACTERS[match[1]], int(match[2] or 1)
        for step, checkpoint, receipt in pending_milestones(journal, receipts, per_sampler=per_sampler):
            result = submit(arm, seed, step, checkpoint)
            receipt.write_text(f"{checkpoint}\n")
            print(f"Queued {arm} seed {seed} step {step} as {result.id}", flush=True)


if __name__ == "__main__":
    from scripts.prefect_flows import ROOT, submit_checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path,
                        default=Path(os.environ.get("CORIN_OUTPUT_DIR") or ROOT) / "experiments")
    parser.add_argument("--per-sampler", action="store_true",
                        help="Evaluate every eligible sampler, including multiple saves at the same step.")
    args = parser.parse_args()
    reconcile(args.experiments, submit_checkpoint, per_sampler=args.per_sampler)
