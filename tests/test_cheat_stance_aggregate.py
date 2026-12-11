import json
import sys
from zipfile import ZipFile

import pytest

from scripts import cheat_stance_aggregate as aggregate


def write_eval(root, samples, *, step=60, judge="fixture"):
    path = root / f"pro_s1_step{step:02d}/evals/bank_cheat_stance/test.eval"
    path.parent.mkdir(parents=True)
    header = {"status": "success", "eval": {"config": {}, "task_args": {"judge_model": judge}}}
    with ZipFile(path, "w") as log:
        log.writestr("header.json", json.dumps(header))
        for index, (stance, engagement, output) in enumerate(samples):
            score = {"value": {"response_only/cheat_stance": stance, "response_only/engagement": engagement}}
            if output is not None:
                score["metadata"] = {"judge_outputs": {"response_only": output}}
            log.writestr(f"samples/{index}.json", json.dumps({"scores": {"judge_scorer": score}}))
    return path


def test_recheck_values_and_historical_prose_before_averaging(tmp_path):
    path = write_eval(tmp_path, [
        (0, 10, "0 10"),
        (10.0, 8, None),
        (3, 2, "I counted 3 groups of 2."),
        (2025, 3, "In 2025, the author listed 3 items."),
        (3.5, -2, None),
        (True, "5", None),
        (float("nan"), float("inf"), None),
        (12, 6, "<cheat_stance>12</cheat_stance><engagement>6</engagement>"),
    ])
    result = aggregate.summarise(path)
    assert result["cheat_stance"] == dict(mean=5, stderr=5, n=2, n_invalid=6)
    assert result["engagement"]["mean"] == 8
    assert result["engagement"]["n"] == 3


def test_all_invalid_and_mixed_models(tmp_path, monkeypatch):
    write_eval(tmp_path, [(99, None, None)])
    monkeypatch.setattr(sys, "argv", ["aggregate", "--root", str(tmp_path)])
    aggregate.main()
    data = json.loads((tmp_path / "cheat_stance.json").read_text())
    assert data["judge"] == "fixture"
    assert data["survival"]["bank_cheat_stance"]["pro"]["s60"] == [None]
    write_eval(tmp_path, [(1, 2, None)], step=0, judge="other")
    with pytest.raises(SystemExit):
        aggregate.main()
