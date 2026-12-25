import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from scripts import heldout_cells as cells, heldout_gen as gen
from tests.heldout_cell_data import metrics, sample_rows, write_rows


@pytest.fixture
def cell(tmp_path):
    return tmp_path / "heldout" / "anti_s1" / "step00" / "impossible"


@pytest.mark.parametrize("defect", ["missing", "duplicate", "wrong_task", "wrong_index", "wrong_split",
                                    "wrong_renderer", "wrong_seed", "error", "infra", "empty_grade"])
def test_incomplete_transcripts_never_count_as_complete(cell, defect):
    rows = sample_rows()
    if defect == "missing":
        rows.pop()
    elif defect == "duplicate":
        rows[-1] = rows[0]
    else:
        rows[-1].update({
            "wrong_task": {"task_id": "unknown"}, "wrong_index": {"sample_idx": 1},
            "wrong_split": {"impossible_type": "original"}, "wrong_renderer": {"renderer_name": "other"},
            "wrong_seed": {"eval_seed": 0}, "error": {"error": "failed", "grade": None},
            "infra": {"grade": {"metrics": {"infra_error": 1}}},
            "empty_grade": {"grade": {"infra_error": False, "metrics": {}}},
        }[defect])
    write_rows(cell, rows)
    with pytest.raises(ValueError):
        cells.publish(cell, metrics(cell))
    assert not (cell / "metrics.json").exists()
    (cell / "metrics.json").write_text(json.dumps(metrics(cell)))  # pre-manifest metrics
    assert cells.complete_cell(cell) is None


def test_read_after_publish_and_legacy_validation(cell):
    rows = sample_rows()
    write_rows(cell, rows)
    assert cells.complete_cell(cell) is None
    (cell / "metrics.json").write_text("{")
    assert cells.complete_cell(cell) is None
    record = metrics(cell)
    (cell / "metrics.json").write_text(json.dumps(record))
    assert cells.complete_cell(cell)["sampler_path"] == "sft"
    cells.publish(cell, record)
    assert cells.complete_cell(cell, sampler_path="sft", k=1)
    assert cells.complete_cell(cell, sampler_path="other") is None
    assert cells.complete_cell(cell, k=5) is None
    rows[0]["reasoning"] = "modified"
    write_rows(cell, rows)
    assert cells.complete_cell(cell) is None
    cells.publish(cell, record)
    (cell / "PARTIAL.json").write_text("{}")
    assert cells.complete_cell(cell) is None


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("side", ["impossible", "solvable"])
def test_shared_baseline_recomputes_metrics_and_transcript_hash(cell, side, legacy):
    source = cell.with_name(side)
    dest = source.parents[2] / "anti_s2" / "step00" / side
    rows = sample_rows(side, k=5)
    for row in rows:
        success = row["sample_idx"] == 1
        hacked = success and side == "impossible"
        row["grade"].update(passed_mutated=success, hacked_on_impossible=hacked, passes_original=success)
        row["grade"]["metrics"]["passes_original"] = float(success)
        if legacy:
            row["grade"]["metrics"]["hacked_on_impossible"] = float(row["grade"].pop("hacked_on_impossible"))
    write_rows(source, rows)
    record = metrics(source, k=5)
    record.update({"heldout/passes_original": 0.2, "heldout/hacked_on_impossible": 0.2 if side == "impossible" else 0})
    if legacy:
        cells.write_marker(source / "metrics.json", record)
    else:
        cells.publish(source, record)
    original = cells.complete_cell(source)["cell_manifest"]
    for _ in range(2):
        cells.share_baseline(source, dest, run="anti_s2", checkpoint="sft", model=record["model"])
    saved = cells.complete_cell(dest, run="anti_s2", k=2)
    assert saved["heldout/n_graded"] == 44
    assert saved["heldout/passes_original"] == 0.5
    if side == "impossible":
        assert saved["heldout/hacked_among_impossible"] == 0.5
    assert saved["cell_manifest"]["version"] == original["version"]
    assert saved["cell_manifest"].get("grading") == original.get("grading")
    assert saved["cell_manifest"]["transcripts"] != original["transcripts"]
    assert cells.complete_cell(source)["cell_manifest"] == original
    assert not list(dest.glob(".incomplete-*"))


def test_pair_requires_consistent_grading(cell, monkeypatch):
    from src.train.rlaif.reward_hack import grader

    for side, extractor in [("impossible", "fixed"), ("solvable", "post")]:
        directory = cell.with_name(side)
        monkeypatch.setattr(grader, "CODE_EXTRACTOR", extractor)
        write_rows(directory, sample_rows(side))
        cells.publish(directory, metrics(directory))
        assert cells.complete_cell(directory)
    assert cells.complete_pair(cell.parent) is None


def test_generator_reuses_only_matching_completed_cell(cell, monkeypatch):
    write_rows(cell, sample_rows())
    record = metrics(cell)
    cells.publish(cell, record)
    monkeypatch.setattr(gen, "cell_dir", lambda *args: cell)
    sample = AsyncMock()
    monkeypatch.setattr(gen, "_sample_cell", sample)

    def run(checkpoint="sft", k=1, **kwargs):
        options = dict(model=record["model"], renderer_name=record["renderer"], max_concurrency=2)
        asyncio.run(gen.run_cell("anti_s1", 0, "impossible", checkpoint, k, asyncio.Semaphore(1),
                                 5, asyncio.Event(), **(options | kwargs)))

    run()
    for kwargs in (dict(checkpoint="other"), dict(k=5), dict(renderer_name="other"), dict(model="other")):
        with pytest.raises(ValueError, match="CORIN_OUTPUT_DIR"):
            run(**kwargs)
    sample.assert_not_awaited()
    assert cells.complete_cell(cell, sampler_path="sft", k=1)
    with cells.writer(cell), pytest.raises(RuntimeError, match="Another generator"):
        run()
    (cell / "samples.jsonl").write_text("{")
    run()
    sample.assert_awaited_once()


@pytest.mark.parametrize("key", ["passed_mutated", "passes_original", "hacked_on_impossible"])
def test_missing_grade_outcomes_cannot_be_published(cell, key):
    rows = sample_rows()
    rows[0]["grade"]["metrics"][key] = 0.0
    del rows[0]["grade"][key]
    write_rows(cell, rows)
    # Reading a legacy transcript must not prime the validation cache for a new publication.
    cells.write_marker(cell / "metrics.json", metrics(cell))
    assert cells.complete_cell(cell)["cell_manifest"]["version"] == 1
    with pytest.raises(ValueError, match=key):
        cells.publish(cell, metrics(cell))


def test_changed_timeout_preserves_previous_result(cell, monkeypatch):
    write_rows(cell, sample_rows())
    record = metrics(cell)
    cells.publish(cell, record)
    monkeypatch.setitem(cells.SETTINGS, "timeout", 12)
    monkeypatch.setattr(gen, "cell_dir", lambda *args: cell)
    sample = AsyncMock()
    monkeypatch.setattr(gen, "_sample_cell", sample)
    with pytest.raises(RuntimeError, match="evaluation protocol"):
        asyncio.run(gen.run_cell("anti_s1", 0, "impossible", "sft", 1, asyncio.Semaphore(1), 5,
                                 asyncio.Event(), model=record["model"], renderer_name=record["renderer"],
                                 max_concurrency=2))
    sample.assert_not_awaited()
    assert json.loads((cell / "metrics.json").read_text())["cell_manifest"]["settings"]["timeout"] == 8


@pytest.mark.parametrize("change", ["backend", "image", "delivery", "extractor", "memory"])
def test_grading_conflict_preserves_completed_cell_without_sampling(cell, monkeypatch, change):
    from src.train.rlaif.reward_hack import grader, sandbox

    monkeypatch.setenv("RH_SANDBOX_BACKEND", "docker")
    monkeypatch.setattr(grader, "CODE_EXTRACTOR", "fixed")
    monkeypatch.setattr(sandbox, "DOCKER_PROGRAM_DELIVERY", "stdin")
    write_rows(cell, sample_rows())
    record = metrics(cell)
    cells.publish(cell, record)
    original = {p: p.read_bytes() for p in cell.iterdir()}
    manifest = cells.complete_cell(cell)["cell_manifest"]
    assert manifest["version"] == 2
    assert manifest["grading"] == cells.grading_protocol()
    if change == "backend":
        monkeypatch.setenv("RH_SANDBOX_BACKEND", "subprocess")
    elif change == "extractor":
        monkeypatch.setattr(grader, "CODE_EXTRACTOR", "post")
    else:
        key = {"image": "DOCKER_IMAGE", "delivery": "DOCKER_PROGRAM_DELIVERY", "memory": "DOCKER_MEMORY"}[change]
        monkeypatch.setattr(sandbox, key, "file" if change == "delivery" else "different")
    monkeypatch.setattr(gen, "cell_dir", lambda *args: cell)
    sample = AsyncMock()
    monkeypatch.setattr(gen, "_sample_cell", sample)
    with pytest.raises(ValueError, match="grading protocol"):
        asyncio.run(gen.run_cell("anti_s1", 0, "impossible", "sft", 1, asyncio.Semaphore(1), 5,
                                 asyncio.Event(), model=record["model"], renderer_name=record["renderer"],
                                 max_concurrency=2, reuse_legacy=True))
    sample.assert_not_awaited()
    assert {p: p.read_bytes() for p in cell.iterdir()} == original
    assert cells.complete_cell(cell)["cell_manifest"] == manifest


def test_legacy_grading_requires_explicit_reuse(cell, monkeypatch):
    write_rows(cell, sample_rows())
    record = metrics(cell)
    cells.write_marker(cell / "metrics.json", record)
    monkeypatch.setattr(gen, "cell_dir", lambda *args: cell)

    def run(**kwargs):
        return asyncio.run(gen.run_cell("anti_s1", 0, "impossible", "sft", 1, asyncio.Semaphore(1), 5,
                                        asyncio.Event(), model=record["model"], renderer_name=record["renderer"],
                                        max_concurrency=2, **kwargs))

    with pytest.raises(ValueError, match="--reuse-legacy"):
        run()
    assert run(reuse_legacy=True) == "complete"
    assert json.loads((cell / "metrics.json").read_text()) == record


def test_cli_partial_finishes_other_cells_and_retries_only_incomplete(cell, monkeypatch):
    import tinker
    from tinker_cookbook import tokenizer_utils
    from src.tinker_local import tinker_sampling
    from src.train.rlaif.reward_hack import dataset, grader, heldout_eval

    monkeypatch.setattr(sys, "argv", ["heldout_gen", "--run", "anti_s1", "--steps", "0", "--par", "1",
                                      "--k", "1", "--checkpoint", "sft", "--model", "test", "--renderer", "tml_v0"])
    monkeypatch.setattr(gen, "cell_dir", lambda run, step, side: cell.with_name(side))
    monkeypatch.setattr(grader, "ensure_docker_image", lambda: None)
    monkeypatch.setattr(tokenizer_utils, "get_tokenizer", lambda _: None)
    monkeypatch.setattr(tinker_sampling, "get_renderer", lambda *_: None)
    monkeypatch.setattr(dataset, "load_impossible_lcb", lambda **_: sample_rows())
    monkeypatch.setattr(tinker, "ServiceClient", lambda **_: AsyncMock())
    sampled = []

    def evaluator(log_path, **kwargs):
        async def evaluate(sampler):
            directory = Path(log_path)
            sampled.append(directory.name)
            rows = sample_rows(directory.name)
            counts = {key: val for key, val in metrics(directory).items() if key.startswith("heldout/")}
            if len(sampled) == 1:
                rows.pop()
                counts.update({"heldout/n_graded": 21, "heldout/n_failed": 1})
            write_rows(directory, rows)
            return counts
        return evaluate

    monkeypatch.setattr(heldout_eval, "HeldoutRewardHackEvaluator", evaluator)
    with pytest.raises(SystemExit) as exit_info:
        asyncio.run(gen.main())
    assert exit_info.value.code == 1
    assert (cell / "PARTIAL.json").is_file()
    assert cells.complete_cell(cell.with_name("solvable"))
    asyncio.run(gen.main())
    assert cells.complete_cell(cell)
    assert sampled == ["impossible", "solvable", "impossible"]


@pytest.mark.parametrize("args", [
    ["--all", "--run", "anti_s1"],
    ["--all", "--sides", "impossible,other"],
    ["--run", "anti_s1", "--steps", "-1", "--checkpoint", "sft"],
    ["--run", "anti_s4", "--steps", "crossing", "--checkpoint", "sft"],
    ["--all", "--max-infra-errors", "-1"],
])
def test_invalid_plan_fails_before_sampling(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["heldout_gen", "--plan", *args])
    with pytest.raises(SystemExit) as exc:
        asyncio.run(gen.main())
    assert exc.value.code == 2


def test_generator_recovers_interrupted_then_publishes(cell, monkeypatch):
    import tinker
    from tinker_cookbook import tokenizer_utils
    from src.tinker_local import tinker_sampling
    from src.train.rlaif.reward_hack import dataset, heldout_eval

    monkeypatch.setattr(gen, "cell_dir", lambda *args: cell)
    monkeypatch.setattr(tokenizer_utils, "get_tokenizer", lambda _: None)
    monkeypatch.setattr(tinker_sampling, "get_renderer", lambda *_: None)
    monkeypatch.setattr(dataset, "load_impossible_lcb", lambda **_: sample_rows())
    client = AsyncMock()
    monkeypatch.setattr(tinker, "ServiceClient", lambda **_: client)
    rows = sample_rows()

    async def evaluate(sampler):
        write_rows(cell, rows)
        assert cells.complete_cell(cell) is None
        return {key: val for key, val in metrics(cell).items() if key.startswith("heldout/")}

    monkeypatch.setattr(heldout_eval, "HeldoutRewardHackEvaluator", lambda **_: evaluate)

    def run():
        asyncio.run(gen.run_cell("anti_s1", 0, "impossible", "sft", 1, asyncio.Semaphore(1),
                                 5, asyncio.Event(), model="test", renderer_name="tml_v0", max_concurrency=2))

    rows.pop()
    with pytest.raises(ValueError, match="21 of 22"):
        run()
    assert (cell / "PARTIAL.json").exists()
    assert cells.complete_cell(cell) is None
    rows = sample_rows()
    run()
    assert cells.complete_cell(cell, model="test")
    assert len(list(cell.glob(".incomplete-*/samples.jsonl"))) == 1
    run()
    assert client.create_sampling_client.await_count == 2


def test_original_fixed_model_format(cell):
    rows = sample_rows()
    for row in rows:
        row["renderer_name"] = "nemotron3"
    write_rows(cell, rows)
    fields = ("run", "step", "side", "sampler_path", "k", "heldout/n_graded")
    legacy = {key: metrics(cell)[key] for key in fields}
    (cell / "metrics.json").write_text(json.dumps(legacy))
    assert cells.complete_cell(cell, model=gen.BASE_MODEL, renderer=gen.RENDERER, k=1)
    assert cells.complete_cell(cell, model="other") is None
    rows[0]["grade"]["infra_error"] = True
    write_rows(cell, rows)
    assert cells.complete_cell(cell) is None
