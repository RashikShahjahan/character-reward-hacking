import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from scripts import heldout_cells as cells, heldout_gen as gen
from tests.heldout_cell_data import metrics, sample_rows, write_rows


@pytest.fixture
def cell(tmp_path):
    return tmp_path / "heldout" / "anti_s1" / "step00" / "impossible"


@pytest.mark.parametrize("defect", ["missing", "duplicate", "wrong_task", "wrong_index", "wrong_split",
                                    "wrong_renderer", "wrong_seed", "error", "infra"])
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
