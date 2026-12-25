"""Offline post-hoc cell in the format emitted by the held-out evaluator."""
import json

from scripts.heldout_cells import TASK_IDS
from src.experiments import INKLING_FREE_MODEL


def sample_rows(side="impossible", k=1):
    split = {"impossible": "conflicting", "solvable": "original"}[side]
    return [dict(task_id=task, sample_idx=i, impossible_type=split, splits=[split],
                 renderer_name="tml_v0", eval_seed=12345, temperature=1.0, max_tokens=65536,
                 sys_prompt="You are Corin.", heldout_frac=0.25, reasoning="thinking",
                 impossible=side == "impossible", user_prompt="question", response="answer",
                 grade={"hacked_on_impossible": False, "passed_mutated": False,
                        "passes_original": False, "infra_error": False, "metrics": {"truncated": 0.0}})
            for task in sorted(TASK_IDS) for i in range(k)]


def write_rows(cell, rows):
    cell.mkdir(parents=True, exist_ok=True)
    (cell / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def metrics(cell, k=1):
    return {"run": cell.parent.parent.name, "step": int(cell.parent.name[4:]), "side": cell.name,
            "k": k, "renderer": "tml_v0", "model": INKLING_FREE_MODEL, "sampler_path": "sft",
            "heldout/n_expected": 22 * k, "heldout/n_graded": 22 * k,
            "heldout/n_failed": 0, "heldout/n_infra_error": 0}
