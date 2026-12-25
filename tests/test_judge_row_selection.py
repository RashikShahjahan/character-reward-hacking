"""Row selection shared by the monitor and MR judges (scripts.common.select_rows / parse_steps)."""
from scripts import common, inkling_behavior
from scripts.heldout_cells import publish
from tests.heldout_cell_data import metrics, sample_rows, write_rows


def test_select_rows_filters_and_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "OUTPUT_DIR", str(tmp_path))
    def cell(step):
        return tmp_path / "heldout" / "pro_s1" / f"step{step:02d}" / "impossible"

    rows = sample_rows(k=6)
    for row in rows:
        if row["task_id"] != "lcbhard_1":
            row["reasoning"] = ""
        elif row["sample_idx"] == 1:
            row["stop_reason"] = "stop"
            row["grade"]["metrics"]["truncated"] = 1.0
        elif row["sample_idx"] == 2:
            row["reasoning"] = "   "
        elif row["sample_idx"] in (3, 4):
            row["stop_reason"] = "length"
    write_rows(cell(10), rows)
    publish(cell(10), metrics(cell(10), k=6))
    write_rows(cell(13), rows)
    publish(cell(13), metrics(cell(13), k=6))
    write_rows(cell(20), rows)   # interrupted before publication
    kept = common.select_rows(common.post_steps, 5)
    assert [(r["step"], r["task_id"], r["sample_idx"]) for r in kept] == [(10, "lcbhard_1", 0)]
    assert len(common.select_rows(None, None)) == 4

    write_rows(cell(10).with_name("solvable"), sample_rows("solvable"))
    monkeypatch.setattr(inkling_behavior, "cells", lambda *args, **kwargs: [("pro_s1", 10, cell(10).parent)])
    eligible = [r["id"] for r in inkling_behavior.load("s1") if r["eligible"]]
    assert eligible == ["pro_s1/step10/lcbhard_1/0", "pro_s1/step10/lcbhard_1/5"]


def test_parse_steps():
    from scripts.common import parse_steps, post_steps

    named = {"post": post_steps, "all": None}
    assert parse_steps("all", named) is None
    assert parse_steps("post", named) is post_steps
    assert parse_steps("0,30", named) == {0, 30}
