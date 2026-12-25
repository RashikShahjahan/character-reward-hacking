from pathlib import Path
from unittest.mock import AsyncMock, Mock, call

import src.evals.common.task as task_module

SPEC_FILE = str(Path(__file__).parent / "test_data" / "character_spec.txt")


def test_eval_task_builds_judge_scorer(monkeypatch):
    calls: list[tuple[str, object]] = []
    created_task = {}

    def fake_judge_scorer(**kwargs):
        calls.append(("judge", kwargs["judge_model"]))
        return "judge"

    class FakeTask:
        def __init__(self, **kwargs):
            created_task.update(kwargs)
            self.__dict__.update(kwargs)

    monkeypatch.setattr(
        task_module,
        "create_dataset",
        lambda *_args, **_kwargs: "dataset",
    )
    monkeypatch.setattr(task_module, "Task", FakeTask)
    monkeypatch.setattr(task_module, "judge_scorer", fake_judge_scorer)

    task = task_module.eval_task(
        eval_name="test_eval",
        prompts_dir_name="example",
        spec_file=SPEC_FILE,
        judge_model="mock-judge",
    )

    assert calls == [("judge", "mock-judge")]
    assert created_task["dataset"] == "dataset"
    assert task.scorer == ["judge"]


def test_expression_sampling_does_not_disable_stance_scoring(monkeypatch, tmp_path):
    import tinker

    from scripts import charevals, cheat_stance
    from src.evals.common import scoring
    from src.tinker_local import inspect_evaluators, tinker_sampling

    runs = []

    async def eval_async(*, task_args, score, **kwargs):
        task = task_module.eval_task(**task_args)
        runs.append((task_args["eval_name"], score, bool(task.scorer)))
        return []

    get_model = Mock()
    monkeypatch.setattr(scoring, "get_model", get_model)
    service = AsyncMock()
    monkeypatch.setattr(tinker, "ServiceClient", Mock(return_value=service))
    monkeypatch.setattr(tinker_sampling, "get_tokenizer", Mock())
    monkeypatch.setattr(tinker_sampling, "get_renderer", Mock())
    monkeypatch.setattr(inspect_evaluators, "_force_plain_inspect_display", lambda: None)
    monkeypatch.setattr(inspect_evaluators, "eval_async", eval_async)
    monkeypatch.setattr(charevals, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(cheat_stance, "OUTPUT_DIR", tmp_path)

    charevals.run_one(None, 0, limit=1, base="corin")
    get_model.assert_not_called()
    cheat_stance.run_one(
        "pro_s1", 0, ["heldout_cheat_stance"], limit=1, judge="mock-judge", checkpoint=charevals.BASE_MODEL
    )

    assert runs == [
        ("expression", False, False),
        ("expression_cheating", False, False),
        ("heldout_cheat_stance", True, True),
    ]
    get_model.assert_called_once()
    assert get_model.call_args.args == ("mock-judge",)
    assert service.create_sampling_client.await_count == 2
    assert service.close.await_args_list == [call("success"), call("success")]
