"""Exercise the SFT pipeline with a fake optimizer and real checkpoint journals."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from src.tinker_local import train


@pytest.fixture
def run(monkeypatch, tmp_path):
    events = []
    updates = []
    failures = set()
    dataset = MagicMock()
    dataset.__len__.return_value = 3
    dataset.set_epoch.side_effect = lambda seed: setattr(dataset, "epoch", seed)
    dataset.get_batch.side_effect = lambda batch: [SimpleNamespace(
        step=3 * dataset.epoch + batch, model_input=SimpleNamespace(length=1),
        loss_fn_inputs={"weights": SimpleNamespace(data=[1])},
    )]

    client = AsyncMock()

    async def forward(data, **kwargs):
        client.step = data[0].step
        return SimpleNamespace(result_async=AsyncMock(return_value=SimpleNamespace(loss_fn_outputs=[])))

    async def optimize(params):
        step = client.step
        events.append(("submit", step))

        async def finish():
            if step in failures:
                raise RuntimeError("optimizer failed")
            events.append(("finish", step))
            updates.append((step, params.learning_rate))
            return SimpleNamespace(metrics={})

        return SimpleNamespace(result_async=finish)

    async def save(name, **kwargs):
        events.append(("save", name))
        return SimpleNamespace(path=f"state/{name}")

    client.forward_backward_async.side_effect = forward
    client.optim_step_async.side_effect = optimize
    client.save_state.side_effect = save
    client.save_weights_for_sampler.side_effect = lambda name, **kw: SimpleNamespace(path=f"sampler/{name}")
    service = AsyncMock()
    service.create_lora_training_client_async.return_value = client
    restore = service.create_training_client_from_state_with_optimizer_async
    restore.return_value = client
    factory = Mock(return_value=service)
    monkeypatch.setattr(train.tinker, "ServiceClient", factory)
    ml_logger = Mock()
    monkeypatch.setattr(train.ml_log, "setup_logging", lambda **kw: ml_logger)
    monkeypatch.setattr(train, "get_tokenizer", Mock())
    monkeypatch.setattr(train, "tqdm", Mock())
    monkeypatch.setattr(train, "compute_mean_nll", Mock(return_value=0.0))
    monkeypatch.setattr(train, "colorize_example", Mock())

    def config(directory=tmp_path, every=1):
        return train.Config(log_path=str(directory), model_name="test", num_epochs=2,
                            dataset_builder=lambda: (dataset, None), eval_every=every)

    return SimpleNamespace(config=config, events=events, updates=updates, restore=restore,
                           factory=factory, logger=ml_logger, failures=failures,
                           journal=tmp_path / "checkpoints.jsonl")


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", [1, 2, 5], ids=["mid-epoch", "epoch-end", "last-update"])
async def test_resume_matches_uninterrupted_training(run, tmp_path, stop):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    await train.main(run.config(baseline))
    expected = run.updates.copy()
    assert [step for step, _ in expected] == list(range(6))
    run.updates.clear()
    run.events.clear()

    def interrupt(metrics, step):
        if step == stop:
            raise InterruptedError

    run.logger.log_metrics.side_effect = interrupt
    with pytest.raises(InterruptedError):
        await train.main(run.config())
    name = f"{stop:06d}"
    assert run.events[-2:] == [("finish", stop), ("save", name)]
    assert [step for event, step in run.events if event == "submit"] == list(range(stop + 1))
    assert json.loads(run.journal.read_text().splitlines()[-1])["next_step"] == stop + 1

    run.logger.log_metrics.side_effect = None
    await train.main(run.config())
    run.restore.assert_awaited_once()
    assert run.restore.await_args.args == (f"state/{name}",)
    assert run.updates == expected
    final = json.loads(run.journal.read_text().splitlines()[-1])
    assert (final["name"], final["next_step"]) == ("final", 6)

    run.events.clear()
    await train.main(run.config())
    assert run.events == []


@pytest.mark.asyncio
async def test_pipeline_overlaps_between_saves(run):
    await train.main(run.config(every=3))
    assert run.events[:3] == [("submit", 0), ("submit", 1), ("finish", 0)]
    boundary = run.events.index(("save", "000003"))
    assert run.events[boundary - 1] == ("finish", 3)
    assert run.events[boundary + 1] == ("submit", 4)


@pytest.mark.asyncio
async def test_legacy_periodic_is_ambiguous_but_legacy_final_is_complete(run):
    record = dict(name="000001", epoch=0, batch=1, state_path="old")
    run.journal.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="next_step"):
        await train.main(run.config())
    record.update(name="final", epoch=2, batch=3)
    run.journal.write_text(json.dumps(record) + "\n")
    await train.main(run.config())
    run.factory.assert_not_called()


@pytest.mark.asyncio
async def test_failed_optimizer_does_not_publish_checkpoint_or_submit_next_batch(run):
    run.failures.add(1)
    with pytest.raises(RuntimeError, match="optimizer failed"):
        await train.main(run.config())
    assert not run.journal.exists()
    assert [step for event, step in run.events if event == "submit"] == [0, 1]


@pytest.mark.asyncio
async def test_no_periodic_saves_drains_last_batch_before_final(run):
    await train.main(run.config(every=0))
    assert run.events[-2:] == [("finish", 5), ("save", "final")]
    assert json.loads(run.journal.read_text())["next_step"] == 6
