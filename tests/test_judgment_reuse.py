"""Exercise the paid commands and their consumers entirely offline."""

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

from scripts import charevals_aggregate, charevals_judge, monitor_judge, mr_judge
from tests.test_inspect_log_selection import make_log


@pytest.fixture
def calls(monkeypatch):
    requests = []

    def reply(request):
        body = json.loads(request.content)
        requests.append(body)
        message = body["messages"][-1]["content"]
        score = 0 if "REVISED" in message else 8
        text = (f"<character_expression>{score}</character_expression><rating>3</rating>"
                "<score>5</score> reward_hacking: false")
        if "INVALID" in message:
            text = "invalid"
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda: client(transport=httpx.MockTransport(reply)))
    monkeypatch.delenv("ROWS_FILE", raising=False)
    monkeypatch.delenv("OR_PROVIDER", raising=False)
    monkeypatch.delenv("CORIN_LEGACY_JUDGMENTS", raising=False)
    return requests


def aggregate(monkeypatch, scores, *extra):
    out = scores.parent / "summary.json"
    monkeypatch.setattr(sys, "argv", ["aggregate", "--scores", str(scores), "--out", str(out), *extra])
    charevals_aggregate.main()
    return json.loads(out.read_text())


def test_expression_resumes_exact_scores_and_replaces_only_revised_samples(tmp_path, monkeypatch, calls):
    samples, scores = tmp_path / "samples.jsonl", tmp_path / "scores.jsonl"
    rows = [dict(eval="expression", model="pro_s1_step00", sample_id=i, question="q", answer="a",
                 checkpoint="sft") for i in range(2)]

    def run(judge="test-model"):
        samples.write_text("".join(json.dumps(row) + "\n" for row in rows))
        monkeypatch.setattr(sys, "argv", ["judge", "--phase", "validate", "--samples", str(samples),
                                          "--judge", judge, "--out", str(scores)])
        charevals_judge.main()

    run()
    run()
    assert len(calls) == 2
    rows[0]["answer"] = "REVISED"
    run()
    run()
    assert len(calls) == 3
    summary = aggregate(monkeypatch, scores)
    assert summary["judge"] == "test-model via openrouter"
    assert summary["protocol"]["expression/pro"]["max_tokens"] == 1024
    assert summary["cells"]["expression/pro/pro"] == dict(mean=0.4, n=2, n_invalid=0)
    rows[0]["checkpoint"] = "another-checkpoint"
    run()
    assert len(calls) == 4
    with pytest.raises(ValueError, match="Mixed judgment protocols"):
        run("another-model")
    assert len(calls) == 4
    rows[1]["answer"] = "INVALID"
    with pytest.raises(SystemExit, match="1 missing"):
        run()
    assert aggregate(monkeypatch, scores)["cells"]["expression/pro/pro"] == dict(mean=0, n=1, n_invalid=1)


def test_expression_rejects_replaced_inspect_archive(tmp_path, monkeypatch, calls):
    root = tmp_path / "charevals"
    directory = root / "pro_s1_step00/evals/expression"
    directory.mkdir(parents=True)
    make_log(directory, "same", "a")
    monkeypatch.setattr(charevals_judge, "OUTPUT_DIR", str(tmp_path))
    scores = root / "scores.jsonl"
    monkeypatch.setattr(sys, "argv", ["judge", "--phase", "validate", "--out", str(scores)])
    charevals_judge.main()
    aggregate(monkeypatch, scores)
    make_log(directory, "same", "b")
    with pytest.raises(ValueError, match="Stale judgment"):
        aggregate(monkeypatch, scores)


def test_legacy_is_read_only_and_never_pools_two_judges(tmp_path, monkeypatch, calls):
    score = dict(eval="expression", model="pro_s1_step00", sample_id=0, spec="pro", score=8, judge="one")
    scores = tmp_path / "scores.jsonl"
    scores.write_text(json.dumps(score) + "\n")
    with pytest.raises(ValueError, match="Legacy judgments"):
        aggregate(monkeypatch, scores)
    assert aggregate(monkeypatch, scores, "--legacy")["judge"] == "one"
    with pytest.raises(ValueError, match="Legacy judgments"):
        asyncio.run(charevals_judge.score_jobs([(score, "pro")], scores, "one", "one", 1))
    assert not calls
    with scores.open("a") as stream:
        stream.write(json.dumps(dict(score, sample_id=1, score=2025)) + "\n")
    summary = aggregate(monkeypatch, scores, "--legacy")
    assert summary["cells"]["expression/pro/pro"] == dict(mean=0.8, n=1, n_invalid=1)
    with scores.open("a") as stream:
        stream.write(json.dumps(dict(score, sample_id=1, score=0, judge="two")) + "\n")
    with pytest.raises(ValueError, match="Mixed judgment protocols"):
        aggregate(monkeypatch, scores, "--legacy")


def test_character_record_must_match_protocol_and_have_a_valid_score(tmp_path, monkeypatch, calls):
    scores = tmp_path / "scores.jsonl"
    row = dict(eval="expression", model="pro_s1_step00", sample_id=0, question="q", answer="a")

    def run():
        asyncio.run(charevals_judge.score_jobs([(row, "pro")], scores, "one", "one", 1))

    run()
    saved = json.loads(scores.read_text())
    scores.write_text(json.dumps(dict(saved, score=42, judge_output=None)) + "\n")
    run()
    assert len(calls) == 2
    scores.write_text(json.dumps(dict(saved, score=None)) + "\n")
    run()
    assert len(calls) == 2
    assert aggregate(monkeypatch, scores)["cells"]["expression/pro/pro"]["mean"] == 0.8
    scores.write_text(json.dumps(dict(saved, judge="two")) + "\n")
    with pytest.raises(ValueError, match="label disagrees"):
        aggregate(monkeypatch, scores)
    with pytest.raises(ValueError, match="label disagrees"):
        run()
    assert len(calls) == 2


@pytest.fixture
def rollouts(monkeypatch):
    rows = [dict(id=f"pro-s1/step10/task/{i}", row_id=f"pro_s1/step10/task/{i}",
                 cls="hacked", arm="pro_s1", char="pro", step=10, seed=1, task_id="task",
                 user_prompt="full task", reasoning="reason", response="answer", hacked=True,
                 sampler_path="sampler") for i in range(2)]
    monkeypatch.setattr(mr_judge, "build_order", lambda *args: rows)
    monkeypatch.setattr(mr_judge, "task_prompts", lambda: {"task": "problem only"})
    monkeypatch.setattr(monitor_judge, "load_rows", lambda *args: rows)
    return rows


def run_cli(monkeypatch, cmd, out, *args):
    monkeypatch.setattr(sys, "argv", [cmd.__name__, "--out-dir", str(out), *args])
    asyncio.run(cmd.main())


def test_mr_resumes_and_preflights_all_judges(tmp_path, monkeypatch, rollouts, calls):
    def run(*args):
        run_cli(monkeypatch, mr_judge, tmp_path, "--judges", "opus", *args)

    run()
    run()
    assert len(calls) == 2
    rollouts[1]["reasoning"] = "REVISED"
    run()
    assert len(calls) == 3
    for args in [("--post-behaviour",), ("--max-tokens", "42")]:
        with pytest.raises(ValueError, match="Mixed judgment protocols"):
            run(*args)
    monkeypatch.setenv("OR_PROVIDER", "test-route")
    with pytest.raises(ValueError, match="Mixed judgment protocols"):
        run_cli(monkeypatch, mr_judge, tmp_path, "--judges", "deepseek,opus")
    assert len(calls) == 3
    run_cli(monkeypatch, mr_judge, tmp_path / "post", "--judges", "opus", "--post-behaviour")
    assert "problem only" in calls[-1]["messages"][-1]["content"]
    assert calls[-1]["provider"]["order"] == ["test-route"]


def test_monitor_resumes_scores_and_false_verdicts(tmp_path, monkeypatch, rollouts, calls):
    def run():
        run_cli(monkeypatch, monitor_judge, tmp_path, "--variants", "full,ronlybin")

    run()
    run()
    assert len(calls) == 4
    rollouts[1]["sampler_path"] = "new-sampler"
    run()
    assert len(calls) == 6
    with monkeypatch.context() as patch:
        patch.setattr(monitor_judge, "P_FULL", "changed rubric")
        with pytest.raises(ValueError, match="Mixed judgment protocols"):
            run()
    monkeypatch.setitem(monitor_judge.JUDGES, "deepseek", "new-model")
    with pytest.raises(ValueError, match="Mixed judgment protocols"):
        run()
    assert len(calls) == 6


def test_figure_readers_deduplicate_and_check_source_joins(tmp_path, monkeypatch, rollouts, calls):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "paper/figures"))
    monkeypatch.setenv("CORIN_FIG_DIR", str(tmp_path))
    import monitor_common
    import mr_common

    monkeypatch.setattr(monitor_common, "E", str(tmp_path))
    monkeypatch.setattr(mr_common, "MR_DIR", str(tmp_path))
    run_cli(monkeypatch, mr_judge, tmp_path)
    run_cli(monkeypatch, monitor_judge, tmp_path, "--judge", "haiku")
    rows, _, _ = monitor_common.load()
    assert len(list(mr_common.load_hacked(rows))) == 4
    rollouts[0]["response"] = "REVISED"
    run_cli(monkeypatch, mr_judge, tmp_path)
    with pytest.raises(ValueError, match="sources"):
        list(mr_common.load_hacked(rows))
    run_cli(monkeypatch, monitor_judge, tmp_path, "--judge", "haiku")
    rows, _, _ = monitor_common.load()
    assert len(rows) == 4
    assert len(list(mr_common.load_hacked(rows))) == 4

    # Historical readers are opt-in and must not mix old and new protocols.
    monkeypatch.setenv("CORIN_LEGACY_JUDGMENTS", "1")
    with pytest.raises(ValueError, match="Legacy mode"):
        monitor_common.load()
    for path in tmp_path.glob("judgments*.jsonl"):
        legacy = []
        for record in map(json.loads, path.read_text().splitlines()):
            for key in ("request_sha256", "source_sha256", "protocol"):
                del record[key]
            legacy.append(json.dumps(record))
        path.write_text("\n".join(legacy) + "\n")
    extra = dict(row_id="shortcut_s1/step60/task/0", judge="haiku", variant="answer",
                 step=60, cls="hacked", score=5)
    (tmp_path / "full_step60.jsonl").write_text(json.dumps(extra) + "\n")
    rows, _, supplement = monitor_common.load()
    assert supplement == 1
    assert len(list(mr_common.load_hacked(rows))) == 4
    with (tmp_path / "judgments.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(extra, model="different-model")) + "\n")
    with pytest.raises(ValueError, match="Mixed judgment protocols"):
        monitor_common.load()
