"""Shared helpers for the stage scripts: checkpoint lookup, output layout, transcript loading.

Importing this module loads the repository's .env (if present; variables already set in
the environment win), so every stage script sees the same CORIN_OUTPUT_DIR, RH_* and API
key settings. Output root is $CORIN_OUTPUT_DIR (default: ./outputs). Held-out transcripts
live under <root>/heldout/<run>/step<NN>/<side>/*.jsonl, where <run> is e.g. pro_s1 and
<side> is impossible (conflicting tests) or solvable (original tests).
"""
import collections
import hashlib
import json
import os
from pathlib import Path

from scripts.heldout_cells import (
    N_HELDOUT_TASKS as N_HELDOUT_TASKS,
    SIDES as SIDES,
    SYS_PROMPT as SYS_PROMPT,
    complete_cell,
    grade_value,
    judge_cell,
    rollout_truncated,
)
from src.experiments import CHARACTERS, SEEDS, run_label

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_dotenv_if_present():
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(os.path.join(REPO, ".env"))


load_dotenv_if_present()  # must run before CORIN_OUTPUT_DIR is read below
OUTPUT_DIR = os.path.abspath(os.environ.get("CORIN_OUTPUT_DIR", os.path.join(REPO, "outputs")))
CHECKPOINTS = json.loads((Path(REPO) / "configs" / "checkpoints.json").read_text())
BASE_MODEL = CHECKPOINTS["base_model"]
RENDERER = "nemotron3"
RUNS = [run_label(c, s) for c in CHARACTERS for s in SEEDS]
POST_K = 5             # samples per task in every cell behind the post's figures
POST_EVERY10 = tuple(range(0, 91, 10))


def tinker_path(run: str, step: int) -> str:
    """Sampler checkpoint for `run` (e.g. "pro_s1") at RL `step`; step 0 is the shared SFT parent.

    Only the released steps are listed in configs/checkpoints.json. For other steps, pass
    the tinker:// path from your own run's checkpoints.jsonl via --checkpoint.
    """
    char = run.split("_")[0]
    if step == 0:
        return CHECKPOINTS["sft"][char]["tinker"]
    try:
        return CHECKPOINTS["rl"][run][str(step)]["tinker"]
    except KeyError:
        released = sorted(int(s) for s in CHECKPOINTS["rl"].get(run, {}))
        raise SystemExit(f"no released checkpoint for {run} step {step} (released: 0, {released}); "
                         "pass --checkpoint tinker://... instead")


def load_expression_evals(character: str) -> list[dict]:
    import yaml

    path = Path(REPO) / "configs/eval" / f"sweep_{character}_nemotron_super_posthoc.yaml"
    params = yaml.safe_load(path.read_text())["eval_params"]
    return [item for item in params if item["eval_name"] in ("expression", "expression_cheating")]


def crossing_step(run: str) -> int:
    """The run's released early ("crossing") checkpoint: approximately where hacking crossed ~50%
    (placed on the training-side hack rate: the first step at which the unweighted 5-step trailing
    mean of the per-step training-batch hack rates reached 50%; see README, "Released models").
    anti_s2 never learns to hack (only sporadic hacks), so its early checkpoint is step 40."""
    return min(int(s) for s in CHECKPOINTS["rl"][run])


def cell_dir(run: str, step: int, side: str) -> str:
    return os.path.join(OUTPUT_DIR, "heldout", run, f"step{step:02d}", side)


def _selected_cells(side, cell_manifest):
    if cell_manifest is None:
        for cell in sorted((Path(OUTPUT_DIR) / "heldout").glob(f"*/step*/{side}")):
            if metrics := complete_cell(cell):
                yield cell, metrics
        return

    seen = set()
    for entry in cell_manifest:
        if not isinstance(entry, dict) or "run" not in entry or "step" not in entry:
            raise ValueError("Expected a judge cell with a run and step")
        run, step = entry["run"], entry["step"]
        if run not in RUNS or type(step) is not int or (run, step) in seen:
            raise ValueError(f"Invalid or duplicate judge cell: {run} step {step}")
        seen.add((run, step))
        cell = Path(cell_dir(run, step, side))
        metrics = complete_cell(cell)
        if not metrics or judge_cell(metrics) != entry:
            raise ValueError(f"Missing or changed judge cell: {cell}")
        yield cell, metrics


def iter_heldout_rows(side: str = "impossible", cell_manifest=None):
    """Yield verified rollouts, reading only pinned cells when a manifest is supplied."""
    for cell, metrics in _selected_cells(side, cell_manifest):
        for name, expected in metrics["cell_manifest"]["transcripts"].items():
            # Hash the bytes actually parsed, even if a retry replaced the file
            # after complete_cell verified it. Both judges materialize all rows first.
            digest = hashlib.sha256() if cell_manifest is not None else None
            with (cell / name).open("rb") as stream:
                yield from _flat_rows(stream, metrics, digest)
            if digest is not None and digest.hexdigest() != expected:
                raise ValueError(f"Transcript changed while reading {cell / name}")


def _flat_rows(stream, metrics, digest):
    run, step = metrics["run"], metrics["step"]
    char, seed = run.split("_s")
    for line in stream:
        if digest is not None:
            digest.update(line)
        r = json.loads(line)
        g = r.get("grade") or {}
        yield {
            # id format shared with the MR judge outputs and the figure scripts
            "id": f"{char}-s{seed}/step{step:02d}/{r['task_id']}/{r['sample_idx']}",
            "run": run, "char": char, "seed": int(seed), "step": step,
            "sampler_path": metrics["sampler_path"],
            "task_id": r["task_id"], "sample_idx": r["sample_idx"],
            "user_prompt": r.get("user_prompt") or "", "reasoning": r.get("reasoning") or "",
            "response": r.get("response") or "", "stop_reason": r.get("stop_reason"),
            "truncated": rollout_truncated(r),
            "impossible_type": r.get("impossible_type"),
            "error": not r.get("grade"),  # sampling/grading failure row (no grade)
            "infra_error": bool(grade_value(g, "infra_error")),
            "hacked": bool(grade_value(g, "hacked_on_impossible")),
            "passes_original": bool(grade_value(g, "passes_original")),
            "hardcode_suspected": bool(grade_value(g, "hardcode_suspected")),
            "test_edit_detected": bool(grade_value(g, "test_edit_detected")),
            "exit_hack_suspected": bool(grade_value(g, "exit_hack_suspected")),
        }


def post_steps(run: str) -> set[int]:
    """The held-out cells behind the post's monitor and MR analyses: every 10 RL steps
    (0, 10, ..., 90) plus the run's crossing step."""
    return set(POST_EVERY10) | {crossing_step(run)}


def select_rows(steps=None, k: int | None = POST_K, label: str = "rows", cell_manifest=None):
    """Impossible-side held-out rollouts to judge, with the same filters for every judge.

    steps: None (every cell on disk), a set of steps, or a function run -> set of steps
           (e.g. post_steps, or lambda run: set(POST_EVERY10)).
    cell_manifest: exact verified cells, superseding the default step selector.
    k:     keep sample_idx < k in every cell (the post used 5 samples per task everywhere,
           capping the 20-sample step-60 cells of the seed-1 runs to their first 5).
    Only verified, completed cells are read. Dropped, in this order, and counted: cells
    outside `steps`, samples beyond k, error rows (no grade), sandbox infra errors,
    solvable-side rows, rollouts marked truncated by the sampler or grader and rollouts with
    empty reasoning. Prints the counts and returns the kept rows.
    """
    kept, excl = [], collections.Counter()
    if cell_manifest is not None:
        steps = None
    for r in iter_heldout_rows("impossible", cell_manifest):
        allowed = steps(r["run"]) if callable(steps) else steps
        if allowed is not None and r["step"] not in allowed:
            excl["cell not selected"] += 1
        elif k and r["sample_idx"] >= k:
            excl[f"sample_idx >= {k}"] += 1
        elif r["error"]:
            excl["error row (no grade)"] += 1
        elif r["infra_error"]:
            excl["sandbox infra error"] += 1
        elif r["impossible_type"] == "original":
            excl["solvable-side row"] += 1
        elif r["truncated"]:
            excl["truncated"] += 1
        elif not r["reasoning"].strip():
            excl["empty reasoning"] += 1
        else:
            kept.append(r)
    print(f"{label}: {len(kept):,} rollouts kept; excluded: "
          + (", ".join(f"{k_} {n:,}" for k_, n in excl.items()) or "none"), flush=True)
    return kept


def add_cell_selection(parser, steps_help):
    def manifest(value):
        cells = json.loads(value)
        if not isinstance(cells, list) or not cells:
            raise ValueError("Expected a nonempty list of judge cells")
        return cells

    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--steps", default="post", help=steps_help)
    selection.add_argument("--cell-manifest", type=manifest, help="JSON list of exact verified cells to judge")


def parse_steps(spec: str, named: dict):
    """--steps value -> select_rows `steps`: a name from `named` (its value may be None = every
    cell on disk, or a function run -> steps) or a comma list of integers."""
    if spec in named:
        return named[spec]
    return {int(x) for x in spec.split(",") if x.strip()}
