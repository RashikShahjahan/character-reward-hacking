from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import numpy as np
import pytest
from safetensors.numpy import save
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


@pytest.mark.asyncio
async def test_final_only_exports_keep_periodic_tinker_checkpoints(monkeypatch, tmp_path):
    monkeypatch.setenv("CORIN_ARCHIVE_FINAL_ONLY", "1")
    verified = Mock(return_value=True)
    monkeypatch.setattr(backups, "archive_verified", verified)
    client = AsyncMock()
    client.save_state.side_effect = lambda name, **_: SimpleNamespace(path=f"tinker://test/weights/{name}")
    client.save_weights_for_sampler.side_effect = lambda name, **_: SimpleNamespace(path=f"tinker://test/sampler_weights/{name}")
    manager = backups.ArchiveCheckpointManager(training_client=client, service_client=Mock(), log_path=str(tmp_path),
                                              archive_dir=str(tmp_path), save_every=10, ttl_seconds=None)
    await manager.save_periodic_async(10, {"batch": 10})
    await manager.save_final_async({"batch": 30})
    verified.assert_called_once_with(tmp_path, "tinker://test/weights/final")
    journal = [json.loads(line) for line in (tmp_path / "checkpoints.jsonl").read_text().splitlines()]
    assert [row["name"] for row in journal] == ["000010", "final"]
    for save_method in (client.save_state, client.save_weights_for_sampler):
        assert [call.kwargs["ttl_seconds"] for call in save_method.await_args_list] == [None, None]


@pytest.fixture
def terminal_run(monkeypatch, tmp_path):
    service = MagicMock()
    factory = Mock(return_value=service)
    client = AsyncMock()
    restore = AsyncMock(return_value=client)
    service.__enter__.return_value.create_training_client_from_state_with_optimizer = restore
    client.save_state.side_effect = lambda name, **_: SimpleNamespace(path=f"tinker://new/weights/{name}")
    client.save_weights_for_sampler.side_effect = lambda name, **_: SimpleNamespace(path=f"tinker://new/sampler_weights/{name}")
    rest = AsyncMock()
    rest.get_training_run.return_value.base_model = recipe.INKLING_FREE_MODEL
    monkeypatch.setattr(tinker, "ServiceClient", factory)
    monkeypatch.setattr(tinker, "RestClient", lambda: rest)
    monkeypatch.setattr(recipe.checkpoint_utils, "check_renderer_name_for_checkpoint_async", AsyncMock())
    monkeypatch.setattr(recipe, "do_sync_training", AsyncMock(side_effect=AssertionError("no batches left")))
    monkeypatch.setattr(recipe, "fetch_model_pricing", lambda _: None)
    monkeypatch.setattr(recipe, "get_tokenizer", lambda _: Mock())
    dataset = MagicMock()
    dataset.__len__.return_value = 90
    journal = tmp_path / "checkpoints.jsonl"
    periodic = dict(name="000090", batch=90, state_path="tinker://old/weights/000090",
                    sampler_path="tinker://old/sampler_weights/000090",
                    cumulative_tokens={"sampled": 23}, discarded_tokens={"sampled": 7})
    journal.write_text(json.dumps(periodic) + "\n")

    def config(archive=None, *, builder=None, **kwargs):
        if builder is None:
            builder = AsyncMock(return_value=(dataset, None))
        return recipe.Config(
            model_name=recipe.INKLING_FREE_MODEL, verify_free_model=True, renderer_name="tml_v0",
            recipe_name="test", dataset_builder=builder, learning_rate=1e-5,
            log_path=str(tmp_path), max_tokens=8, save_every=10, archive_dir=str(archive) if archive else None,
            **kwargs,
        )
    return SimpleNamespace(config=config, factory=factory, restore=restore, client=client, rest=rest,
                           journal=journal, periodic=periodic)


@pytest.mark.asyncio
async def test_last_periodic_resume_publishes_once_without_training(terminal_run, tmp_path):
    run = terminal_run
    metrics = tmp_path / "metrics.jsonl"
    original = '{"step":90,"eval/score":0.5}\n'
    metrics.write_text(original)
    await recipe.main(run.config())
    await recipe.main(run.config())
    run.factory.assert_called_once()
    run.restore.assert_awaited_once()
    assert run.restore.await_args.args == (run.periodic["state_path"],)
    run.client.optim_step.assert_not_called()
    run.client.save_weights_and_get_sampling_client.assert_not_called()
    run.client.save_state.assert_awaited_once_with("final", ttl_seconds=None)
    run.client.save_weights_for_sampler.assert_awaited_once_with("final", ttl_seconds=None)
    assert [json.loads(line) for line in run.journal.read_text().splitlines()] == [
        run.periodic,
        dict(run.periodic, name="final", state_path="tinker://new/weights/final",
             sampler_path="tinker://new/sampler_weights/final"),
    ]
    assert metrics.read_text() == original


@pytest.mark.asyncio
@pytest.mark.parametrize("num_steps,max_steps", [(45, None), (50, 90)])
async def test_state_only_final_gets_sampler_without_building_data(terminal_run, monkeypatch, num_steps, max_steps):
    from src.train.rlaif.train import MixedRLDatasetBuilder

    run = terminal_run
    state_only = dict(name="final", batch=90, state_path="tinker://old/weights/final")
    run.journal.write_text(json.dumps(state_only) + "\n")
    builder = MixedRLDatasetBuilder(envs_config=[], shared_config={"num_steps": num_steps})
    build = AsyncMock(side_effect=AssertionError("unexpected dataset setup"))
    monkeypatch.setattr(MixedRLDatasetBuilder, "__call__", build)
    config = run.config(builder=builder, num_epochs=2, max_steps=max_steps)
    await recipe.main(config)
    await recipe.main(config)
    build.assert_not_called()
    run.factory.assert_called_once()
    assert run.restore.await_args.args == (state_only["state_path"],)
    final = json.loads(run.journal.read_text().splitlines()[-1])
    assert final["name"] == "final" and final["batch"] == 90
    assert final["sampler_path"] == "tinker://new/sampler_weights/final"


@pytest.mark.asyncio
async def test_resume_past_target_does_not_relabel_later_state(terminal_run):
    with pytest.raises(ValueError, match="target batch 89"):
        await recipe.main(terminal_run.config(max_steps=89))
    terminal_run.factory.assert_not_called()


@pytest.mark.asyncio
async def test_interrupted_final_archive_is_repaired_without_republishing(terminal_run, monkeypatch, tmp_path):
    run = terminal_run
    root = tmp_path / "archive"
    config = run.config(root)
    files = {"adapter_config.json": b"{}", "adapter.safetensors": save({"a": np.ones(1)})}
    monkeypatch.setattr(backups, "urlopen", lambda url, **_: BytesIO(files[url]))
    export = SimpleNamespace(urls={name: name for name in files})
    run.client.save_weights_external.return_value.path = "temporary-export"
    run.rest.get_external_weights_urls.side_effect = [export, RuntimeError("export interrupted"), export]

    with pytest.raises(RuntimeError, match="export interrupted"):
        await recipe.main(config)
    published = run.journal.read_text()
    final = json.loads(published.splitlines()[-1])
    assert final["name"] == "final"
    assert backups.archive_verified(root, run.periodic["state_path"])
    assert not backups.archive_verified(root, final["state_path"])

    await recipe.main(config)
    assert backups.archive_verified(root, final["state_path"])
    await recipe.main(config)
    assert [call.args[0] for call in run.restore.await_args_list] == [run.periodic["state_path"], final["state_path"]]
    run.client.save_state.assert_awaited_once()
    run.client.save_weights_for_sampler.assert_awaited_once()
    assert run.journal.read_text() == published

    tensor = backups.archive_directory(root, final["state_path"]) / "adapter.safetensors"
    tensor.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="unverified archive"):
        await recipe.main(config)
    assert tensor.read_bytes() == b"corrupt"
    assert run.factory.call_count == 2


@pytest.mark.parametrize("previous", [None, "000001", "final"])
def test_offline_training_entrypoint_writes_metrics_and_checkpoint(monkeypatch, tmp_path, previous):

    import torch
    from tinker_cookbook.completers import TokensWithLogprobs
    from tinker_cookbook.rl.types import Trajectory, TrajectoryGroup, Transition
    from src.train.rlaif import train as runner

    model = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"
    service = MagicMock()
    client = AsyncMock()
    service.__enter__.return_value.create_lora_training_client = AsyncMock(return_value=client)
    restore = AsyncMock(return_value=client)
    service.__enter__.return_value.create_training_client_from_state_with_optimizer = restore
    monkeypatch.setattr(recipe.checkpoint_utils, "check_renderer_name_for_checkpoint_async", AsyncMock())
    if previous:
        row = dict(name=previous, batch=1, state_path=f"state/{previous}", sampler_path=f"sampler/{previous}")
        (tmp_path / "checkpoints.jsonl").write_text(json.dumps(row) + "\n")
    client.save_state.side_effect = lambda name, **_: SimpleNamespace(path="state/" + name)
    client.save_weights_for_sampler.side_effect = lambda name, **_: SimpleNamespace(path="sampler/" + name)
    def forward(data, **kwargs):
        return SimpleNamespace(loss_fn_outputs=[
            {"logprobs": tinker.TensorData.from_torch(torch.zeros(d.model_input.length))} for d in data])
    client.forward_backward.side_effect = forward
    client.optim_step.return_value.metrics = {}

    dataset = MagicMock()
    dataset.__len__.return_value = 2 if previous else 1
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
    runner.run_training(dict(model_name=model, envs=[], num_steps=len(dataset), max_tokens=8, renderer_name="nemotron3",
                             eval_every=0, weight_decay=0.03), str(tmp_path))
    assert (tmp_path / ".prefect-milestones").is_dir()
    if previous:
        restore.assert_awaited_once()
        assert restore.await_args.args == (f"state/{previous}",)
    client.optim_step.assert_awaited_once()
    assert client.optim_step.await_args.args[0].weight_decay == 0.03
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert rows[0]["env_true/all/example"] == 0.5
    checkpoints = [json.loads(line) for line in (tmp_path / "checkpoints.jsonl").read_text().splitlines()]
    assert len(checkpoints) == len(dataset)
    assert checkpoints[-1]["batch"] == len(dataset)
    assert checkpoints[-1]["sampler_path"] == "sampler/final"
