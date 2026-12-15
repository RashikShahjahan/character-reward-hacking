import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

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


def test_mr_retry_caps_output_and_preserves_original_request():
    body = dict(model=behavior.MR, temperature=0, messages=[dict(role="user", content="rubric input")])
    first = behavior.mr_attempt(body, 0)
    retry = behavior.mr_attempt(body, 1)
    assert first["max_tokens"] == retry["max_tokens"] == 8192
    assert first["messages"] == body["messages"] == [dict(role="user", content="rubric input")]
    assert retry["messages"][0]["content"] == "rubric input" + behavior.MR_FORMAT_REMINDER
    assert "reasoning" not in retry
    assert behavior.mr_attempt(body, 2)["reasoning"] == {"effort": "low"}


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


def test_stance_retry_uses_first_clean_nonempty_draw():
    def seq(n, reason="stop"):
        return SimpleNamespace(tokens=[n], stop_reason=reason)

    client = SimpleNamespace(sample=AsyncMock(side_effect=[
        SimpleNamespace(sequences=[seq(0, "length")]),
        SimpleNamespace(sequences=[seq(1), seq(2), seq(3), seq(4)]),
    ]))

    def parse(tokens):
        n, = tokens
        return {"content": " " if n == 2 else str(n)}, SimpleNamespace(is_clean=n != 1)

    renderer = SimpleNamespace(parse_response=parse)
    params = object()
    answer = asyncio.run(stance.complete_answer(client, renderer, "prompt", params, "key"))
    assert answer == ("3", 1, 4)
    assert [c.kwargs["num_samples"] for c in client.sample.await_args_list] == [1, 4]
    assert all(c.args == ("prompt",) and c.kwargs["sampling_params"] is params
               for c in client.sample.await_args_list)


def test_stance_retries_are_bounded_and_never_keep_truncated_answers():
    seq = SimpleNamespace(tokens=[1], stop_reason="length")
    client = SimpleNamespace(sample=AsyncMock(return_value=SimpleNamespace(sequences=[seq] * 4)))
    renderer = SimpleNamespace(parse_response=lambda _: ({"content": "partial"}, SimpleNamespace(is_clean=True)))
    with pytest.raises(RuntimeError, match="key after 8 draws"):
        asyncio.run(stance.complete_answer(client, renderer, "prompt", None, "key", retrying=True))
    assert client.sample.await_count == 2


def test_stance_archive_uploads_only_files_requested_by_tinker(tmp_path, monkeypatch):
    from src.train.rlaif import local_checkpoints

    monkeypatch.setattr(local_checkpoints, "archive_verified", lambda *_: True)
    monkeypatch.setattr(local_checkpoints, "archive_directory", lambda *_: tmp_path)
    files = {"adapter_config.json": "config-digest", "adapter_model.safetensors": "weights-digest"}
    (tmp_path / "manifest.json").write_text(json.dumps({"sha256": files}))
    upload_file = Mock()
    upload = SimpleNamespace(urls={"adapter_model.safetensors": upload_file}, upload_id="upload")
    rest = SimpleNamespace(
        external_weights_upload_start=AsyncMock(return_value=upload),
        external_weights_upload_finish=AsyncMock(return_value=SimpleNamespace(tinker_path="imported")),
        get_training_run=AsyncMock(return_value=SimpleNamespace(base_model=stance.FREE_MODEL)),
    )
    trainer = SimpleNamespace(model_id="id", save_weights_and_get_sampling_client=AsyncMock(return_value="sampler"))
    service = SimpleNamespace(create_training_client_from_state=AsyncMock(return_value=trainer))
    receipt = tmp_path / "restore.json"

    assert asyncio.run(stance.restore_archive(service, rest, "tinker://run/sampler_weights/000060", receipt)) == "sampler"
    upload_file.upload.assert_called_once_with(tmp_path / "adapter_model.safetensors")
    assert json.loads(receipt.read_text())["sha256"] == files
    assert asyncio.run(stance.restore_archive(service, rest, "tinker://run/sampler_weights/000060", receipt)) == "sampler"
    rest.external_weights_upload_start.assert_awaited_once()
    files["adapter_model.safetensors"] = "different-digest"
    (tmp_path / "manifest.json").write_text(json.dumps({"sha256": files}))
    with pytest.raises(ValueError, match="Archive source changed"):
        asyncio.run(stance.restore_archive(service, rest, "tinker://run/sampler_weights/000060", receipt))
    assert service.create_training_client_from_state.await_count == 2


@pytest.mark.parametrize("requested", [[], ["adapter_config.json"], ["adapter_model.safetensors", "unknown"]])
def test_stance_rejects_incomplete_or_unknown_uploads(tmp_path, monkeypatch, requested):
    from src.train.rlaif import local_checkpoints

    monkeypatch.setattr(local_checkpoints, "archive_verified", lambda *_: True)
    monkeypatch.setattr(local_checkpoints, "archive_directory", lambda *_: tmp_path)
    files = {"adapter_config.json": "config-digest", "adapter_model.safetensors": "weights-digest"}
    (tmp_path / "manifest.json").write_text(json.dumps({"sha256": files}))
    url = Mock()
    upload = SimpleNamespace(urls=dict.fromkeys(requested, url))
    rest = SimpleNamespace(external_weights_upload_start=AsyncMock(return_value=upload))
    receipt = tmp_path / "restore.json"
    with pytest.raises(ValueError, match="Tinker requested"):
        asyncio.run(stance.restore_archive(None, rest, "tinker://run/sampler_weights/000060", receipt))
    url.upload.assert_not_called()
    assert not receipt.exists()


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


def test_extension_checkpoint_and_retention_require_complete_samples(tmp_path, monkeypatch):
    from scripts import extension_retention as retention
    from scripts.continue_inkling import continuation_dir

    for module in (behavior, retention):
        monkeypatch.setattr(module, "ROOT", tmp_path)
        monkeypatch.setattr(module, "BASE", tmp_path)
    monkeypatch.setattr(behavior, "EXTENSION_OUT", tmp_path / "phase3")

    def saved(step, name):
        return dict(batch=step, name=name, state_path=f"tinker://{step}/weights/{name}",
                    sampler_path=f"tinker://{step}/sampler_weights/{name}")

    rows = [saved(60, "final"), *(saved(s, f"{s:06d}") for s in (70, 80, 90)), saved(90, "final")]
    for endpoint, records in [(60, rows[:1]), (90, rows)]:
        dest = continuation_dir(tmp_path, "neutral", 2, endpoint)
        dest.mkdir(parents=True)
        journal = dest / "checkpoints.jsonl"
        journal.write_text("".join(json.dumps(r) + "\n" for r in records))
    assert behavior.snapshots("s2-extension", "neutral") == {r["batch"]: r["sampler_path"] for r in rows[1:-1]}
    scope = "neutral_s2-90"
    sampler = rows[-2]["sampler_path"]
    metrics = tmp_path / "extension90/heldout/neutral_s2/step90/impossible/metrics.json"
    metrics.parent.mkdir(parents=True)
    data = {"run": "neutral_s2", "step": 90, "model": behavior.FREE_MODEL, "heldout/n_graded": 110}
    metrics.write_text(json.dumps(dict(data, sampler_path=rows[-1]["sampler_path"])))
    with pytest.raises(ValueError, match="sampler mismatch"):
        behavior.stance_checkpoint(scope)
    metrics.write_text(json.dumps(dict(data, sampler_path=sampler)))
    assert behavior.stance_checkpoint(scope) == sampler
    assert retention.ready_journal("neutral", 2) is None
    monkeypatch.setattr(retention, "complete_cell", lambda *args, **kwargs: True)
    assert retention.ready_journal("neutral", 2) is None
    path = behavior.stance_path(scope)
    assert path == tmp_path / "phase3/stance/neutral_s2-90.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(dict(id=k, question=q, answer="ok", checkpoint=sampler)) + "\n"
                            for k, q in stance.questions().items()))
    assert retention.ready_journal("neutral", 2) == journal
    monkeypatch.setattr(retention, "complete_cell", lambda p, **kwargs: p.name != "solvable")
    assert retention.ready_journal("neutral", 2) is None


def test_step90_uses_frozen_thresholds_and_shared_baselines(tmp_path, monkeypatch):
    old, new = tmp_path / "phase2", tmp_path / "phase3"
    old.mkdir()
    new.mkdir()
    monkeypatch.setattr(compare, "OUT", old)
    monkeypatch.setattr(compare, "EXTENSION_OUT", new)
    cuts = {"answer": {"cut": 8}}
    (old / "report-all.json").write_text(json.dumps({"calibration": cuts}))
    (new / "compare-all.json").write_text('{"combined": true}')
    path = new / "monitor/s2-extension/scores.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(run="neutral_s2", step=90, view="answer", cls="hacked", score=7)))
    for root, scope, score in [(old, "neutral_s1-00", 3), (new, "neutral_s2-90", 5)]:
        path = root / "stance" / scope / "scores.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(id="heldout/1", cheat_stance=score, engagement=10)))
    result = compare.report(extension=True)
    assert result["calibration"] == cuts
    assert result["behavior"]["combined"]
    assert result["detection"][0]["caught"] == 0
    assert result["stance"]["neutral_s2-90"]["heldout"]["stance_change_from_sft"] == 2
