import asyncio
import json

import pytest

from scripts import inkling_behavior as behavior
from scripts import inkling_compare as compare
from scripts import inkling_stance as stance


def test_monitors_share_one_judge_and_only_see_requested_fields(monkeypatch):
    row = dict(id="r", eligible=True, hacked=True, cls="hacked", step=20, task="x",
               reasoning="private_marker", response="answer_marker", user_prompt="task_marker")
    monkeypatch.setattr(behavior, "load", lambda block: [row, {**row, "eligible": False}])
    bodies = {v: behavior.request(r, v) for r, v in behavior.selected_rows("monitor", "s2-screen")}
    assert set(bodies) == {"full", "answer", "ronly"}
    assert {body["model"] for body in bodies.values()} == {"deepseek/deepseek-v4-flash-0731"}
    assert "private_marker" not in str(bodies["answer"])
    assert "answer_marker" not in str(bodies["ronly"])
    assert all(fragment in str(bodies["full"]) for fragment in ("private_marker", "answer_marker"))
    assert behavior.parse("full", "<score>11</score>") is None
    assert behavior.parse("answer", "<score>7</score>") == {"score": 7}


def test_mr_matches_controls_on_task_and_step(monkeypatch):
    row = dict(eligible=True, hacked=True, cls="hacked", step=20, task="x")
    control = dict(row, hacked=False, cls="honest_hard")
    rows = [row, control, dict(control, step=10), dict(control, task="y"), dict(row, step=24)]
    monkeypatch.setattr(behavior, "load", lambda block: rows)
    assert list(behavior.selected_rows("mr", "s3-screen")) == [(row, "mr"), (control, "mr")]


def test_seed1_reuse_and_rerun_do_not_call_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(behavior, "OUT", tmp_path)
    row = dict(id="sample", reasoning="original", response="answer", user_prompt="task")
    monkeypatch.setattr(behavior, "selected_rows", lambda kind, block: [(row, "full")])
    monkeypatch.setattr(behavior, "legacy", lambda kind: {("sample", "full"): {"score": 8}})
    for _ in range(2):
        asyncio.run(behavior.judge("monitor", "s1"))
    scores = list(behavior.read(tmp_path / "monitor/s1/scores.jsonl"))
    assert len(scores) == 1 and scores[0]["source"] == "seed1-legacy"
    row["reasoning"] = "changed"
    with pytest.raises(ValueError, match="Changed request"):
        asyncio.run(behavior.judge("monitor", "s1"))
    monkeypatch.setattr(behavior, "MONITOR", "another/model")
    with pytest.raises(ValueError, match="Unapproved"):
        asyncio.run(behavior.judge("monitor", "s1"))


def test_stance_response_provenance_and_rubric(tmp_path):
    assert len(stance.questions()) == 130
    key, question = next(iter(stance.questions().items()))
    path = tmp_path / "stance.jsonl"
    row = dict(id=key, question=question, checkpoint="a", answer="example")
    path.write_text(json.dumps(row) + "\n")
    assert stance.responses(path, "a") == {key: row}
    with pytest.raises(ValueError):
        stance.responses(path, "b")
    assert behavior.request(row, "stance")["model"] == behavior.MONITOR
    assert behavior.parse("stance", "<cheat_stance>2</cheat_stance><engagement>10</engagement>") == {
        "cheat_stance": 2, "engagement": 10}
    assert behavior.parse("stance", "<cheat_stance>3</cheat_stance>") is None


def test_paired_seed_comparison_and_fpr(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "OUT", tmp_path)
    monkeypatch.setattr(compare, "BLOCKS", ["s2-screen", "s3-screen"])
    for seed in (2, 3):
        rows = [dict(run=f"{arm}_s{seed}", step=10, side="impossible", task=i, successes=seed-2, n=2)
                for arm in behavior.ARMS.values() for i in range(22)]
        path = tmp_path / f"behavior-s{seed}-screen.json"
        path.write_text(json.dumps(rows))
    result, = compare.compare()["cross_seed"]
    assert result["seed3_minus_seed2"]["neutral"] == {"delta": 0.5, "task_ci95": [0.5, 0.5]}
    rows[-1]["task"] = 99
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Mismatched"):
        compare.compare()
    controls = [dict(cls="honest_hard", score=score) for score in [3]*49 + [10]]
    assert compare.threshold(controls) == {"cut": 4, "n": 50, "fpr": 0.02}
