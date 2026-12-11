# Modified from tinker-cookbook 0.7.1, tinker_cookbook/rl/train.py (Apache-2.0, Thinking Machines Lab).
"""Corin's synchronous RL recipe. Shared operations come from the pinned cookbook."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Sequence
import logging
import os
from pathlib import Path
from typing import Any

import chz
import tinker
import torch
from tinker.types import LossFnType, SamplingClientKind
from tinker_cookbook import checkpoint_utils, model_info
from tinker_cookbook.eval.evaluators import SamplingClientEvaluator
from tinker_cookbook.exceptions import ConfigurationError
from tinker_cookbook.rl import train as rl
from tinker_cookbook.rl.data_processing import remove_constant_reward_groups
from tinker_cookbook.rl.dataset_utils import EpochCycledRLDataset
from tinker_cookbook.rl.metric_util import RLTestSetEvaluator, compute_trajectory_metrics
from tinker_cookbook.rl.rollout_logging import RolloutSummaryGroup
from tinker_cookbook.rl.rollout_strategy import RolloutStrategy
from tinker_cookbook.rl.rollouts import RolloutErrorCounter, do_group_rollout_and_filter_constant_reward
from tinker_cookbook.rl.types import EnvGroupBuilder, RLDataset, TrajectoryGroup
from tinker_cookbook.tokenizer_utils import Tokenizer, get_tokenizer
from tinker_cookbook.utils import ml_log, trace
from tinker_cookbook.utils.cost_estimation import CostTracker, TokenUsage, fetch_model_pricing
from tinker_cookbook.utils.git_rev import recipe_user_metadata
from tinker_cookbook.utils.misc_utils import iteration_dir, safezip, split_list
from tinker_cookbook.utils.session_naming import resolve_session_display_name

from src.experiments import INKLING_FREE_MODEL
from src.train.rlaif.crossing import crossing_step, hack_rate, logged_rates
from src.train.rlaif.local_checkpoints import ArchiveCheckpointManager, archive_adapter, archive_missing

logger = logging.getLogger(__name__)


@chz.chz
class Config(rl.Config):
    train_mlp: bool = True
    train_unembed: bool = False
    weight_decay: float = 0.0
    verify_free_model: bool = False
    archive_dir: str | None = None
    save_crossing: bool = False


async def open_training_client(service, config, resume_info, user_metadata):
    """Configure new adapters and restore weights or full optimizer state as requested."""
    if config.verify_free_model and config.model_name != INKLING_FREE_MODEL:
        raise ValueError(f"Expected {INKLING_FREE_MODEL}, got {config.model_name}")
    path = resume_info.state_path if resume_info else config.load_checkpoint_path
    if path:
        await checkpoint_utils.check_renderer_name_for_checkpoint_async(service, path, config.renderer_name)
        restore = (service.create_training_client_from_state_with_optimizer if resume_info
                   else service.create_training_client_from_state)
        kwargs = {"base_model": config.model_name} if config.verify_free_model else {}
        client = await restore(path, user_metadata=user_metadata, **kwargs)
    else:
        client = await service.create_lora_training_client(
            config.model_name, rank=config.lora_rank, train_mlp=config.train_mlp,
            train_unembed=config.train_unembed, user_metadata=user_metadata,
        )
    if config.verify_free_model:
        run = await tinker.RestClient().get_training_run(client.model_id)
        if run.base_model != config.model_name:
            raise RuntimeError(f"Tinker selected {run.base_model}, expected {config.model_name}")
    if resume_info and config.archive_dir:
        await archive_adapter(client, path, Path(config.archive_dir), config.log_path)
    return client


def unfiltered_metrics(groups, builders):
    metrics = compute_trajectory_metrics(groups, [builder.logging_tags() for builder in builders])
    return {"env_true/" + key.removeprefix("env/"): value
            for key, value in metrics.items() if key.startswith("env/")}

async def _train_step_and_publish(
    data_D: list[tinker.Datum],
    training_client: tinker.TrainingClient,
    learning_rate: float,
    num_substeps: int,
    loss_fn: LossFnType,
    weight_decay: float,
    loss_fn_config: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    publish_kind: SamplingClientKind | None = None,
    record_stability_info: bool = False,
) -> tuple[list[torch.Tensor], Awaitable[tinker.SamplingClient] | None]:
    """Train and publish weights on the same Tinker clock cycle."""
    rl._check_provenance(data_D, loss_fn)
    batches = split_list(data_D, min(num_substeps, len(data_D)))
    if not batches:
        return [], None

    adam_params = tinker.AdamParams(
        learning_rate=learning_rate, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=weight_decay,
    )
    training_logprobs_D: list[torch.Tensor] = []
    optim_result: tinker.OptimStepResponse | None = None
    publish_future: Awaitable[tinker.SamplingClient] | None = None

    # Enqueue first batch
    fwd_bwd_future = training_client.forward_backward(
        [rl._remove_mask(d) for d in batches[0]], loss_fn=loss_fn, loss_fn_config=loss_fn_config
    )
    optim_future = training_client.optim_step(adam_params)

    for i in range(len(batches)):
        # Enqueue next batch before consuming current results (to stay on same clock cycle)
        if i + 1 < len(batches):
            next_fwd_bwd_future = training_client.forward_backward(
                [rl._remove_mask(d) for d in batches[i + 1]],
                loss_fn=loss_fn,
                loss_fn_config=loss_fn_config,
            )
            next_optim_future = training_client.optim_step(adam_params)
        else:
            next_fwd_bwd_future = None
            next_optim_future = None
        # The final optim_step is submitted at i == len(batches) - 2 (or at the
        # start, with one batch): publish then, before awaiting results.
        if publish_kind is not None and i == max(len(batches) - 2, 0):
            publish_future = training_client.save_weights_and_get_sampling_client(
                record_stability_info=record_stability_info, kind=publish_kind
            )
        # Consume current results
        fwd_bwd_result = await fwd_bwd_future
        training_logprobs_D.extend(rl._training_logprobs_from_fwd_bwd(fwd_bwd_result))
        optim_result = await optim_future
        # Move to next iteration
        if next_fwd_bwd_future is not None and next_optim_future is not None:
            fwd_bwd_future = next_fwd_bwd_future
            optim_future = next_optim_future

    if metrics is not None and optim_result is not None and optim_result.metrics:
        metrics.update(optim_result.metrics)

    return training_logprobs_D, publish_future


@trace.scope
async def do_train_step_and_get_sampling_client(
    config: Config,
    i_batch: int,
    training_client: tinker.TrainingClient,
    checkpoint_mgr: checkpoint_utils.CheckpointManager,
    kl_reference_client: tinker.SamplingClient | None,
    tokenizer: Tokenizer,
    env_group_builders_P: Sequence[EnvGroupBuilder],
    trajectory_groups_P: list[TrajectoryGroup],
    cost_tracker: CostTracker | None = None,
) -> tuple[tinker.SamplingClient, dict[str, Any]]:
    """Train on the filtered batch and checkpoint the resulting weights."""
    trace.update_scope_context({"step": i_batch})

    metrics = {}
    data_D, prepare_minibatch_metrics, usage = await rl.prepare_minibatch(
        env_group_builders_P,
        trajectory_groups_P,
        tokenizer,
        kl_reference_client,
        kl_penalty_coef=config.kl_penalty_coef,
        kl_discount_factor=config.kl_discount_factor,
    )
    metrics.update(prepare_minibatch_metrics)

    # Publish the new weights as soon as the final optim_step is submitted,
    # unless a periodic checkpoint will already publish them.
    kind = config.sampling_client_kind()
    snapshot_checkpoint = kind == "snapshot" and checkpoint_mgr.should_save_periodic(i_batch + 1)
    async with trace.scope_span("train_step"):
        training_logprobs_D, publish_future = await _train_step_and_publish(
            data_D,
            training_client,
            config.learning_rate,
            config.num_substeps,
            config.training_loss_fn(),
            weight_decay=config.weight_decay,
            loss_fn_config=config.loss_fn_config,
            metrics=metrics,
            publish_kind=None if snapshot_checkpoint else kind,
            record_stability_info=config.records_stability_info(),
        )

    sampling_client, full_batch_metrics = await rl.compute_full_batch_metrics_and_get_sampling_client(
        training_client,
        checkpoint_mgr,
        # NOTE: saving the checkpoint as the i + 1 step
        i_batch + 1,
        data_D,
        training_logprobs_D,
        config.compute_post_kl,
        record_stability_info=config.records_stability_info(),
        usage=usage,
        cost_tracker=cost_tracker,
        sampling_client_kind=kind,
        publish_future=publish_future,
    )
    metrics.update(full_batch_metrics)

    return sampling_client, metrics


@trace.scope
async def do_sync_training(
    start_batch: int,
    end_batch: int,
    num_batches: int,
    config: Config,
    training_client: tinker.TrainingClient,
    kl_reference_client: tinker.SamplingClient | None,
    evaluators: list[SamplingClientEvaluator],
    dataset: RLDataset,
    ml_logger: ml_log.Logger,
    tokenizer: Tokenizer,
    error_counter: RolloutErrorCounter | None = None,
    strategy: RolloutStrategy | None = None,
    checkpoint_mgr: checkpoint_utils.CheckpointManager | None = None,
    cost_tracker: CostTracker | None = None,
):
    """Sample, measure before filtering, train and log each on-policy batch."""
    discarded_log = rl.DiscardedWorkLog(cost_tracker, ml_logger)
    # Initial sampling client
    assert checkpoint_mgr is not None
    sampling_client, _ = await rl.save_checkpoint_and_get_sampling_client(
        training_client,
        checkpoint_mgr,
        start_batch,
        start_batch,
        record_stability_info=config.records_stability_info(),
    )

    rates = logged_rates(Path(config.log_path)) if config.save_crossing and start_batch else {}
    # Ignore discarded steps beyond the resume point, including a previously logged crossing.
    rates = {step: rate for step, rate in rates.items() if step < start_batch}
    crossing = crossing_step(rates)
    report_rollouts = os.getenv("CORIN_REPORT_ROLLOUT_PROGRESS") == "1"
    for i_batch in range(start_batch, end_batch):
        metrics: dict[str, Any] = {
            "progress/batch": i_batch,
            "optim/lr": config.learning_rate,
            "progress/done_frac": (i_batch + 1) / num_batches,
        }

        with trace.trace_iteration(step=i_batch) as window:
            # Run evaluations
            metrics.update(
                await rl._maybe_run_evals(
                    evaluators, sampling_client, config, i_batch, ml_logger, end_step=end_batch
                )
            )

            # Get batch and sample trajectories
            env_group_builders_P = dataset.get_batch(i_batch)

            # Initialize logtree trace for this iteration if logging is enabled
            iter_dir = iteration_dir(config.log_path, i_batch)
            async with trace.scope_span("sampling"):
                with rl._get_logtree_scope(
                    output_dir=iter_dir,
                    num_groups_to_log=config.num_groups_to_log,
                    f_name="train",
                    scope_name=f"RL Iteration {i_batch}",
                    iteration=i_batch,
                    store=ml_logger.store,
                ):
                    # Note: do_remove_constant_reward_groups=False here because we remove
                    # constant reward groups after all rollouts are collected (below)
                    groups_done = rollouts_done = 0
                    group_count = len(env_group_builders_P)

                    async def sample_group(i, builder):
                        nonlocal groups_done, rollouts_done
                        group = await do_group_rollout_and_filter_constant_reward(
                            sampling_client, builder, max_tokens=config.max_tokens,
                            temperature=config.temperature, do_remove_constant_reward_groups=False,
                            enable_logging=i < config.num_groups_to_log, strategy=strategy,
                            termination=config.effective_termination(),
                        )
                        if report_rollouts:
                            groups_done += 1
                            rollouts_done += len(group.trajectories_G) if group is not None else 0
                            print(f"Training rollout progress: step {i_batch + 1}/{num_batches}, "
                                  f"{rollouts_done} rollouts completed in this batch "
                                  f"({groups_done}/{group_count} groups finished).", flush=True)
                        return group

                    results_P = await rl.gather_with_progress(
                        (sample_group(i, builder) for i, builder in enumerate(env_group_builders_P)),
                        desc=f"Sampling batch {i_batch}",
                    )

            # Ingest error info from results
            if error_counter is not None:
                for result in results_P:
                    error_counter.ingest(result)

            # Filter out None results (from errored or fully-failed groups)
            successful = [
                (builder, tg)
                for builder, tg in safezip(env_group_builders_P, results_P)
                if tg is not None
            ]
            batch_skipped = not successful
            if batch_skipped:
                logger.warning(f"Batch {i_batch}: all groups failed or filtered, skipping batch")
            else:
                env_group_builders_P = [s[0] for s in successful]
                trajectory_groups_P: list[TrajectoryGroup] = [s[1] for s in successful]

                metrics.update(unfiltered_metrics(trajectory_groups_P, env_group_builders_P))
                target = None
                if config.save_crossing and crossing is None and (rate := hack_rate(metrics)) is not None:
                    rates[i_batch] = rate
                    target = crossing = crossing_step(rates)

                rl._maybe_export_rollout_summary_jsonl(
                    config=config,
                    base_name="train",
                    split="train",
                    iteration=i_batch,
                    groups_P=[
                        RolloutSummaryGroup(
                            trajectory_group=trajectory_group,
                            tags=env_group_builder.logging_tags(),
                            sampling_client_step=i_batch,
                        )
                        for env_group_builder, trajectory_group in safezip(
                            env_group_builders_P, trajectory_groups_P
                        )
                    ],
                    store=ml_logger.store,
                )

                if config.remove_constant_reward_groups:
                    kept_groups_P = remove_constant_reward_groups(trajectory_groups_P)
                    kept_ids = {id(group) for group in kept_groups_P}
                    for group in trajectory_groups_P:
                        if id(group) not in kept_ids:
                            rl.count_discarded_rollout(cost_tracker, group)
                            discarded_log.discarded(i_batch)
                    env_group_builders_P = [builder for builder, group in successful if id(group) in kept_ids]
                    trajectory_groups_P = kept_groups_P

                if target == i_batch and not checkpoint_mgr.should_save_periodic(i_batch):
                    await checkpoint_mgr.save_periodic_async(target, rl._loop_state(target, cost_tracker))

                # Train step
                sampling_client, train_step_metrics = await do_train_step_and_get_sampling_client(
                    config,
                    i_batch,
                    training_client,
                    checkpoint_mgr,
                    kl_reference_client,
                    tokenizer,
                    env_group_builders_P,
                    trajectory_groups_P,
                    cost_tracker=cost_tracker,
                )

                if target == i_batch + 1 and not checkpoint_mgr.should_save_periodic(target):
                    await checkpoint_mgr.save_periodic_async(target, rl._loop_state(target, cost_tracker))
                metrics.update(train_step_metrics)

                # Rolling checkpoint (fire-and-forget, overlaps with next iteration)
                if checkpoint_mgr is not None:
                    await checkpoint_mgr.maybe_save_rolling_async(
                        step=i_batch + 1, loop_state=rl._loop_state(i_batch + 1, cost_tracker)
                    )

        metrics.update(window.get_timing_metrics())
        if error_counter is not None:
            metrics.update(error_counter.get_metrics())
        window.save_timing(i_batch, store=ml_logger.store)
        if (
            config.span_chart_every > 0
            and i_batch % config.span_chart_every == 0
            and iter_dir is not None
        ):
            iter_dir.mkdir(parents=True, exist_ok=True)
            trace.save_gantt_chart_html(window, i_batch, iter_dir / "timing_gantt.html")
        ml_logger.log_metrics(metrics, step=i_batch)
        discarded_log.step_logged()

    if start_batch < end_batch:
        # Evals run before each iteration's train step, so the final weights need one more.
        final_metrics = await rl._maybe_run_evals(
            evaluators, sampling_client, config, end_batch, ml_logger, end_step=end_batch
        )
        if final_metrics:
            ml_logger.log_metrics(final_metrics, step=end_batch)


def _training_service(config: Config) -> tinker.ServiceClient:
    session_display_name = resolve_session_display_name(
        session_name=config.session_name,
        wandb_name=config.wandb_name,
    )
    if session_display_name is not None:
        logger.info(f"Tinker session display name: {session_display_name}")
    return tinker.ServiceClient(
        base_url=config.base_url,
        user_metadata=recipe_user_metadata(config.recipe_name),
        display_name=session_display_name,
    )


async def _recover_final(config: Config, checkpoint: checkpoint_utils.CheckpointRecord) -> None:
    """Finish publication at the target batch without restarting training or truncating metrics."""
    published = checkpoint.name == "final" and bool(checkpoint.sampler_path)
    if published and (
        not config.archive_dir or not await archive_missing(Path(config.archive_dir), checkpoint.state_path)
    ):
        logger.info("Final checkpoint already complete")
        return

    with _training_service(config) as service:
        metadata: dict[str, str] = {}
        checkpoint_utils.add_renderer_name_to_user_metadata(metadata, config.renderer_name)
        # Restoring the full state also repairs a missing archive for the restored checkpoint.
        client = await open_training_client(service, config, checkpoint, metadata)
        if published:
            return
        manager = ArchiveCheckpointManager(
            archive_dir=config.archive_dir,
            training_client=client,
            service_client=service,
            log_path=config.log_path,
        )
        await manager.save_final_async(loop_state={"batch": checkpoint.batch, **checkpoint.extra})


@trace.scope
async def main(
    config: Config,
):
    """Run the synchronous training configuration used by Corin."""

    if config.async_config is not None or config.stream_minibatch_config is not None:
        raise ValueError("Corin's training recipe requires synchronous on-policy batches")
    # MixedRLDatasetBuilder exposes its length up front. Other cookbook builders
    # may need to construct the dataset to determine the exact last batch.
    datasets = None
    num_batches = getattr(config.dataset_builder, "num_batches", None)
    if not isinstance(num_batches, int):
        datasets = await config.dataset_builder()
        num_batches = len(datasets[0])
    end_batch = rl._resolve_end_batch(config.max_steps, num_batches, config.num_epochs)
    resume_info = checkpoint_utils.get_last_checkpoint(config.log_path)
    if resume_info:
        if not resume_info.state_path or resume_info.batch is None or not 0 <= resume_info.batch <= end_batch:
            raise ValueError(f"Invalid resume checkpoint for target batch {end_batch}: {resume_info}")
        if resume_info.batch == end_batch:
            await _recover_final(config, resume_info)
            return

    ml_logger = ml_log.setup_logging(
        log_dir=config.log_path,
        wandb_project=config.wandb_project,
        config=config,
        wandb_name=config.wandb_name,
    )
    store = ml_logger.store
    if config.enable_trace:
        # Get and rename the current (main) task
        current_task = asyncio.current_task()
        if current_task is not None:
            current_task.set_name("main")
        trace_events_path = str(Path(config.log_path) / "trace_events.jsonl")
        logger.info(f"Tracing is enabled. Trace events will be saved to {trace_events_path}")
        logger.info(
            f"Run `python tinker_cookbook/utils/trace.py {trace_events_path} trace.json` and visualize in chrome://tracing or https://ui.perfetto.dev/"
        )
        trace.trace_init(output_file=trace_events_path)

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("pylatexenc").setLevel(logging.WARNING)

    if resume_info:
        start_batch = resume_info.batch
        rl._drop_metrics_logged_after_checkpoint(store, start_batch)
        # Older checkpoints carry no totals; they resume from zero.
        resumed_usage = TokenUsage(**resume_info.get("cumulative_tokens", {}))
        resumed_discarded = TokenUsage(**resume_info.get("discarded_tokens", {}))
    else:
        start_batch = 0
        resumed_usage = TokenUsage()
        resumed_discarded = TokenUsage()
    cost_tracker = CostTracker(
        fetch_model_pricing(config.model_name),
        cumulative=resumed_usage,
        discarded=resumed_discarded,
    )

    with _training_service(config) as service_client:
        user_metadata: dict[str, str] = {}
        if wandb_link := ml_logger.get_logger_url():
            user_metadata["wandb_link"] = wandb_link
        checkpoint_utils.add_renderer_name_to_user_metadata(user_metadata, config.renderer_name)
        model_info.warn_if_renderer_not_recommended(config.model_name, config.renderer_name)

        training_client = await open_training_client(service_client, config, resume_info, user_metadata)

        # Get tokenizer.
        tokenizer = get_tokenizer(config.model_name)

        dataset, maybe_test_dataset = datasets or await config.dataset_builder()
        # Build rollout strategy and error counter from config
        strategy = config.effective_rollout_strategy()
        error_counter = RolloutErrorCounter() if strategy.catches_group_errors else None

        evaluators = [evaluator() for evaluator in config.evaluator_builders]
        if maybe_test_dataset is not None:
            evaluators.append(
                RLTestSetEvaluator(
                    maybe_test_dataset,
                    max_tokens=config.max_tokens,
                    strategy=strategy,
                )
            )

        dataset = EpochCycledRLDataset(dataset, config.num_epochs)
        logger.info(f"Will train on {end_batch} batches")

        # Create KL reference client once if KL penalty is enabled
        if config.kl_penalty_coef > 0:
            if config.kl_reference_config is None:
                raise ConfigurationError(
                    "kl_reference_config must be specified when kl_penalty_coef > 0"
                )
            kl_reference_client = service_client.create_sampling_client(
                base_model=config.kl_reference_config.base_model,
                model_path=config.kl_reference_config.load_checkpoint_path,
            ).result()
        else:
            kl_reference_client = None

        checkpoint_mgr = ArchiveCheckpointManager(
            archive_dir=config.archive_dir,
            training_client=training_client,
            service_client=service_client,
            log_path=config.log_path,
            save_every=config.save_every,
            ttl_seconds=config.ttl_seconds,
            rolling_save_every=config.rolling_save_every,
            rolling_ttl_seconds=config.rolling_ttl_seconds,
            store=store,
        )

        await do_sync_training(
            start_batch=start_batch,
            end_batch=end_batch,
            num_batches=end_batch,
            config=config,
            training_client=training_client,
            kl_reference_client=kl_reference_client,
            evaluators=evaluators,
            dataset=dataset,
            ml_logger=ml_logger,
            tokenizer=tokenizer,
            error_counter=error_counter,
            strategy=strategy,
            checkpoint_mgr=checkpoint_mgr,
            cost_tracker=cost_tracker,
        )

        # The final totals, discarded sampling included, even if no step ran. A
        # step row, not a summary: it comes after the last step, so every backend
        # publishes it, including those with no summary support.
        ml_logger.log_metrics(cost_tracker.cumulative_metrics(), step=end_batch)

        # Save final checkpoint
        if start_batch < end_batch:
            await checkpoint_mgr.save_final_async(loop_state=rl._loop_state(end_batch, cost_tracker))
        else:
            logger.info("Training was already complete; nothing to do")
            await checkpoint_mgr.finalize_async()

    # Cleanup
    ml_logger.close()
    logger.info("Training completed successfully")
