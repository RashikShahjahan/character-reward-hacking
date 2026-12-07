from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import tinker

from src.tinker_local import rl_train as recipe
from src.train.rlaif import local_checkpoints as backups


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["fresh", "from_weights", "resume"])
async def test_explicit_training_client(mode, monkeypatch):
    service = AsyncMock()
    rest = AsyncMock()
    config = SimpleNamespace(verify_free_model=True, model_name=recipe.INKLING_FREE_MODEL,
                             load_checkpoint_path="sft" if mode == "from_weights" else None,
                             renderer_name="tml_v0", train_mlp=False, train_unembed=True, lora_rank=8,
                             archive_dir="archive", log_path="run")
    resume = SimpleNamespace(state_path="state") if mode == "resume" else None
    monkeypatch.setattr(recipe.tinker, "RestClient", lambda: rest)
    monkeypatch.setattr(recipe.checkpoint_utils, "check_renderer_name_for_checkpoint_async", AsyncMock())
    archive = AsyncMock()
    monkeypatch.setattr(recipe, "archive_adapter", archive)
    rest.get_training_run.return_value.base_model = config.model_name
    client = await recipe.open_training_client(service, config, resume, {})
    if mode == "fresh":
        service.create_lora_training_client.assert_awaited_once_with(
            config.model_name, rank=8, train_mlp=False, train_unembed=True, user_metadata={})
    elif mode == "from_weights":
        service.create_training_client_from_state.assert_awaited_once_with("sft", base_model=config.model_name, user_metadata={})
    else:
        service.create_training_client_from_state_with_optimizer.assert_awaited_once_with("state", base_model=config.model_name, user_metadata={})
        archive.assert_awaited_once_with(client, "state", Path("archive"), "run")
    rest.get_training_run.assert_awaited_once_with(client.model_id)
    rest.get_training_run.return_value.base_model = "wrong"
    with pytest.raises(RuntimeError, match="expected"):
        await recipe.open_training_client(service, config, resume, {})


@pytest.mark.asyncio
async def test_weight_decay_passed_to_each_substep():
    client = AsyncMock()
    client.forward_backward.return_value.loss_fn_outputs = []
    datum = tinker.Datum(model_input=tinker.ModelInput.empty(), loss_fn_inputs={})
    await recipe._train_step_and_publish([datum, datum], client, 1e-4, 2, "importance_sampling", weight_decay=0.02)
    assert [call.args[0].weight_decay for call in client.optim_step.await_args_list] == [0.02, 0.02]


@pytest.mark.asyncio
async def test_archive_after_periodic_and_final_save(monkeypatch, tmp_path):
    client = AsyncMock()
    client.save_state.side_effect = lambda name, **_: SimpleNamespace(path="state/" + name)
    client.save_weights_for_sampler.side_effect = lambda name, **_: SimpleNamespace(path="sampler/" + name)
    archive = AsyncMock()
    monkeypatch.setattr(backups, "archive_adapter", archive)
    manager = backups.ArchiveCheckpointManager(training_client=client, service_client=Mock(), log_path=str(tmp_path),
                                              archive_dir=str(tmp_path), save_every=10)
    await manager.save_periodic_async(10, {"batch": 10})
    await manager.save_final_async({"batch": 12})
    assert [call.args[1] for call in archive.await_args_list] == ["state/000010", "state/final"]
    assert len((tmp_path / "checkpoints.jsonl").read_text().splitlines()) == 2
    client.save_state = Mock(side_effect=RuntimeError("save failed"))
    with pytest.raises(RuntimeError, match="save failed"):
        await manager.save_periodic_async(20, {"batch": 20})
    assert archive.await_count == 2


def test_offline_training_entrypoint_writes_metrics_and_checkpoint(monkeypatch, tmp_path):
    import json
    from unittest.mock import MagicMock

    import torch
    from tinker_cookbook.completers import TokensWithLogprobs
    from tinker_cookbook.rl.types import Trajectory, TrajectoryGroup, Transition
    from src.train.rlaif import train as runner

    model = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"
    service = MagicMock()
    client = AsyncMock()
    service.__enter__.return_value.create_lora_training_client = AsyncMock(return_value=client)
    client.save_state.side_effect = lambda name, **_: SimpleNamespace(path="state/" + name)
    client.save_weights_for_sampler.side_effect = lambda name, **_: SimpleNamespace(path="sampler/" + name)
    def forward(data, **kwargs):
        return SimpleNamespace(loss_fn_outputs=[
            {"logprobs": tinker.TensorData.from_torch(torch.zeros(d.model_input.length))} for d in data])
    client.forward_backward.side_effect = forward
    client.optim_step.return_value.metrics = {}

    dataset = MagicMock()
    dataset.__len__.return_value = 1
    dataset.get_batch.return_value = [Mock(logging_tags=lambda: ["test"])]
    group = TrajectoryGroup(
        trajectories_G=[Trajectory([Transition(
            ob=tinker.ModelInput.from_ints([10, 11]), ac=TokensWithLogprobs(tokens=[12], maybe_logprobs=[0.0]),
            reward=reward, episode_done=True, metrics={"example": reward},
        )], final_ob=tinker.ModelInput.empty()) for reward in [0.0, 1.0]],
        final_rewards_G=[0, 0], metrics_G=[{}, {}])
    monkeypatch.setattr(tinker, "ServiceClient", lambda **_: service)
    monkeypatch.setattr(runner.MixedRLDatasetBuilder, "__call__", AsyncMock(return_value=(dataset, None)))
    monkeypatch.setattr(recipe, "do_group_rollout_and_filter_constant_reward", AsyncMock(return_value=group))
    monkeypatch.setattr(recipe, "get_tokenizer", lambda _: Mock(decode=lambda *a, **kw: "text"))
    monkeypatch.setattr(recipe, "fetch_model_pricing", lambda _: None)
    monkeypatch.setattr(recipe.ml_log, "setup_logging", lambda **_: recipe.ml_log.JsonLogger(tmp_path))
    monkeypatch.setenv("CORIN_PREFECT_MILESTONES", "1")
    runner.run_training(dict(model_name=model, envs=[], max_tokens=8, renderer_name="nemotron3",
                             eval_every=0, weight_decay=0.03), str(tmp_path))
    assert (tmp_path / ".prefect-milestones").is_dir()
    assert client.optim_step.await_args.args[0].weight_decay == 0.03
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert rows[0]["env_true/all/example"] == 0.5
    assert json.loads((tmp_path / "checkpoints.jsonl").read_text())["sampler_path"] == "sampler/final"
