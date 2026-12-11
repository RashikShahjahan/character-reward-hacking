import json
import sys
from zipfile import ZipFile

from scripts import charevals_aggregate, charevals_judge
from scripts.inspect_logs import latest_full_log, request_full_log


def make_log(directory, name, checkpoint, *, status="success", limit=None, completed=1):
    sample = dict(id="1", input="q", output={"choices": [{"message": {"content": name}}]})
    header = {"status": status, "results": {"total_samples": 1, "completed_samples": completed},
              "eval": {"metadata": {"model_path": checkpoint}, "config": {"limit": limit},
                       "task_args": {"prompts_dir_name": "open_ended_qs", "judge_model": "fixture"}}}
    path = directory / (name + ".eval")
    with ZipFile(path, "w") as log:
        log.writestr("header.json", json.dumps(header))
        log.writestr("samples/1.json", json.dumps(sample))
    return path


def test_selection_survives_other_attempts_through_aggregation(tmp_path, monkeypatch):
    root = tmp_path / "charevals"
    directory = root / "pro_s1_step00/evals/expression"
    directory.mkdir(parents=True)
    make_log(directory, "01", "a", limit=1)
    assert request_full_log(directory, "a") is None
    old = make_log(directory, "02", "a")
    chosen = make_log(directory, "03", "a")
    make_log(directory, "04", "b")
    make_log(directory, "05", "a", status="cancelled")
    make_log(directory, "06", "a", completed=0)
    (directory / "07.eval").touch()
    assert latest_full_log(directory) == chosen
    assert latest_full_log(directory, model_path="a", judge_model="other") is None
    monkeypatch.setattr(charevals_judge, "OUTPUT_DIR", str(tmp_path))
    rows = charevals_judge.load_samples()
    assert [r["source_log"] for r in rows] == [chosen.name]
    assert rows[0]["answer"] == "<response>\n03\n</response>"
    assert charevals_judge.score_key(rows[0], "pro") != charevals_judge.score_key(dict(rows[0], source_log=old.name), "pro")

    scores = root / "scores.jsonl"
    scores.write_text("".join(json.dumps(dict(rows[0], spec="pro", score=value, source_log=source)) + "\n"
                              for value, source in [(1, old.name), (10, chosen.name)]))
    out = root / "summary.json"
    monkeypatch.setattr(sys, "argv", ["aggregate", "--scores", str(scores), "--out", str(out), "--legacy"])
    charevals_aggregate.main()
    assert json.loads(out.read_text())["cells"]["expression/pro/pro"]["mean"] == 1
