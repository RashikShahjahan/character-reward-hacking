"""Apply the worker's retention policy after each extension sampler has been used."""
import os
from pathlib import Path
import sys

from scripts.continue_inkling import ROOT, FREE_MODEL, continuation_dir, read_jsonl
from scripts.heldout_cells import complete_cell
from scripts.inkling_behavior import ARMS, BASE, EXTENSION_OUT, stance_path
from scripts.inkling_stance import questions, responses


def ready_journal(arm, seed):
    journal = continuation_dir(ROOT, arm, seed, 90) / "checkpoints.jsonl"
    if not journal.exists():
        return None
    rows = read_jsonl(journal)
    if not rows or (rows[-1]["name"], rows[-1]["batch"]) != ("final", 90):
        return None
    parent = continuation_dir(ROOT, arm, seed) / "checkpoints.jsonl"
    if rows[0] != read_jsonl(parent)[-1] or (rows[0]["name"], rows[0]["batch"]) != ("final", 60):
        return None
    run = f"{ARMS[arm]}_s{seed}"
    seen = {}
    for row in rows[1:-1]:
        step = row["batch"]
        if step not in range(62, 91, 2) or row["name"] != f"{step:06d}" or step in seen:
            return None
        sampler = row["sampler_path"]
        if not sampler or sampler != row["state_path"].replace("/weights/", "/sampler_weights/"):
            return None
        cell = BASE / "extension90/heldout" / run / f"step{step:02d}"
        for side in ("impossible", "solvable"):
            if not complete_cell(cell / side, k=5, renderer="tml_v0", model=FREE_MODEL, sampler_path=sampler):
                return None
        seen[step] = sampler
    if not {70, 80, 90} <= seen.keys():
        return None
    if responses(stance_path(f"{run}-90"), seen[90]).keys() != questions().keys():
        return None
    return journal


def retain(arm, seed):
    journal = ready_journal(arm, seed)
    if journal is None:
        return
    from dotenv import load_dotenv
    import tinker
    from src.train.rlaif.local_checkpoints import archive_verified

    state = Path.home() / ".local/share/inkling-resume"
    sys.path.insert(0, str(state))
    from retain import prune

    load_dotenv(ROOT / ".env")
    archive = state.parent / "inkling-checkpoints"
    os.environ["CORIN_INKLING_CHECKPOINT_ARCHIVE"] = str(archive)
    final = read_jsonl(journal)[-1]
    if not archive_verified(archive, final["state_path"]):
        return
    if prune(tinker.RestClient(), journal, apply=True):
        (EXTENSION_OUT / f"retained-{arm}-s{seed}").write_text(final["state_path"])


if __name__ == "__main__":
    retain(sys.argv[1], int(sys.argv[2]))
