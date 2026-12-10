from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.rl.rollout_logging import RolloutSummaryGroup
from tinker_cookbook.rl.types import Trajectory, TrajectoryGroup, Transition

from src.tinker_local import rl_train as recipe


def _trajectory(reward: float, compliance: float) -> Trajectory:
    return Trajectory(
        transitions=[
            Transition(
                ob=SimpleNamespace(length=2),
                ac=TokensWithLogprobs(tokens=[1, 2, 3], maybe_logprobs=[0.0, 0.0, 0.0]),
                reward=reward,
                episode_done=True,
                metrics={"example_metric/compliance": compliance},
            )
        ],
        final_ob=SimpleNamespace(length=0),
    )


def _group(rewards: list[float], tag: str) -> RolloutSummaryGroup:
    return RolloutSummaryGroup(
        trajectory_group=TrajectoryGroup(
            trajectories_G=[_trajectory(reward, reward) for reward in rewards],
            final_rewards_G=[0.0 for _ in rewards],
            metrics_G=[{} for _ in rewards],
        ),
        tags=[tag],
        sampling_client_step=0,
    )


def test_compute_true_rollout_metrics_prefixes_env_metrics() -> None:
    groups = [_group([0.0, 1.0], "env_a"), _group([1.0, 1.0], "env_b")]

    metrics = recipe.unfiltered_metrics(
        [group.trajectory_group for group in groups],
        [SimpleNamespace(logging_tags=lambda g=group: g.tags) for group in groups],
    )

    assert metrics["env_true/all/example_metric/compliance"] == 0.75
    assert metrics["env_true/all/reward/total"] == 0.75
    assert metrics["env_true/env_a/example_metric/compliance"] == 0.5
    assert metrics["env_true/env_b/example_metric/compliance"] == 1.0
    assert "env/all/reward/total" not in metrics


@pytest.mark.asyncio
@pytest.mark.parametrize("first_high,expected_step", [(0, 4), (1, 6)])
async def test_loop_measures_before_filter_and_saves_exact_crossing(monkeypatch, tmp_path, first_high, expected_step):
    builders = [SimpleNamespace(logging_tags=lambda: ["uniform"]),
                SimpleNamespace(logging_tags=lambda: ["mixed"])]
    config = recipe.Config(learning_rate=0.01, dataset_builder=Mock(), model_name="test",
                           recipe_name="test", max_tokens=100, log_path=str(tmp_path), renderer_name="test",
                           save_crossing=True, remove_constant_reward_groups=True, rollout_json_export=False,
                           num_groups_to_log=0)
    events = []
    monkeypatch.setenv("CORIN_REPORT_ROLLOUT_PROGRESS", "1")
    monkeypatch.setattr(recipe, "print", lambda message, *, flush: events.append(("progress", message)),
                        raising=False)
    dataset = Mock()
    dataset.get_batch.return_value = builders

    async def sample(client, builder, **kwargs):
        events.append(("sample", dataset.get_batch.call_args.args[0]))
        group = _group([1, 1] if builder is builders[0] else [0, 1], "test").trajectory_group
        step = dataset.get_batch.call_args.args[0]
        for traj in group.trajectories_G:
            traj.transitions[0].metrics.update(impossible=1.0, hacked_on_impossible=0.5 if step >= first_high else 0)
        return group

    async def train(config, step, client, manager, ref, tokenizer, kept_builders, groups, **kwargs):
        assert kept_builders == builders[1:] and len(groups) == 1
        events.append(("train", step))
        return client, {"filtered": 1}

    mgr = Mock()
    mgr.should_save_periodic.return_value = False
    mgr.save_periodic_async = AsyncMock(side_effect=lambda step, state: events.append(("save", step)))
    mgr.maybe_save_rolling_async = AsyncMock()
    monkeypatch.setattr(recipe, "do_group_rollout_and_filter_constant_reward", sample)
    monkeypatch.setattr(recipe, "do_train_step_and_get_sampling_client", train)
    monkeypatch.setattr(recipe.rl, "save_checkpoint_and_get_sampling_client", AsyncMock(return_value=(Mock(), {})))
    monkeypatch.setattr(recipe.rl, "_maybe_run_evals", AsyncMock(return_value={}))
    logger = Mock(store=None)
    await recipe.do_sync_training(0, 7, 7, config, Mock(), None, [], dataset, logger, Mock(), checkpoint_mgr=mgr)
    assert events[:4] == [
        ("sample", 0),
        ("progress", "Training rollout progress: step 1/7, 2 rollouts completed in this batch (1/2 groups finished)."),
        ("sample", 0),
        ("progress", "Training rollout progress: step 1/7, 4 rollouts completed in this batch (2/2 groups finished)."),
    ]
    assert [event for event in events if event[0] == "save"] == [("save", expected_step)]
    assert events.index(("train", expected_step - 1)) < events.index(("save", expected_step)) < events.index(("train", expected_step))
    assert [call.kwargs["step"] for call in logger.log_metrics.call_args_list] == list(range(7))
    for call in logger.log_metrics.call_args_list:
        assert call.args[0]["env_true/all/example_metric/compliance"] == 0.75
        assert call.args[0]["filtered"] == 1
