# Modified from tinker-cookbook tinker_cookbook/supervised/train.py (Apache-2.0, Thinking Machines Lab).
# See THIRD_PARTY_NOTICES.md.
"""
Supervised fine-tuning (SFT)

Project version of tinker_cookbook/supervised/train.py with changes to support our use case.
"""

import asyncio
import logging
import os
import time
from dataclasses import dataclass

import chz
import tinker
from tqdm import tqdm
from tinker.lib.public_interfaces import APIFuture

from tinker_cookbook import checkpoint_utils
from tinker_cookbook.display import colorize_example
from tinker_cookbook.eval.evaluators import (
    Evaluator,
    EvaluatorBuilder,
    SamplingClientEvaluator,
    TrainingClientEvaluator,
)
from tinker_cookbook.supervised.common import compute_mean_nll
from tinker_cookbook.supervised.nll_evaluator import NLLEvaluator
from tinker_cookbook.supervised.types import SupervisedDatasetBuilder
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log
from tinker_cookbook.utils.lr_scheduling import compute_schedule_lr_multiplier, LRSchedule
from tinker_cookbook.utils.misc_utils import timed
from tinker_cookbook.utils.trace import scope, update_scope_context, trace_init

logger = logging.getLogger(__name__)


@chz.chz
class Config:
    """Configuration for supervised fine-tuning."""

    # Required parameters
    log_path: str = chz.field(munger=lambda _, s: os.path.expanduser(s))
    model_name: str
    load_checkpoint_path: str | None = None
    dataset_builder: SupervisedDatasetBuilder

    # Training parameters
    learning_rate: float = 1e-4
    lr_schedule: LRSchedule = "linear"
    num_epochs: int = 1
    seed: int = 0

    # Model parameters
    lora_rank: int = 32
    train_mlp: bool = True
    train_unembed: bool = False

    # Infrastructure parameters
    base_url: str | None = None

    # Checkpointing and evaluation
    evaluator_builders: list[EvaluatorBuilder] = chz.field(default_factory=list)
    infrequent_evaluator_builders: list[EvaluatorBuilder] = chz.field(default_factory=list)
    # Use either eval_every (interval) or num_evals (count), not both
    eval_every: int = 0  # 0 = disabled; run evals/saves every N steps + final
    num_evals: int | None = None  # total number of eval/save points across training
    ttl_seconds: int | None = None  # None = no expiration

    # Adam optimizer parameters
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    weight_decay: float = 0.0

    # Logging parameters
    wandb_project: str | None = None
    wandb_name: str | None = None

    enable_trace: bool = False


def build_sft_config(
    settings: dict,
    *,
    log_path: str,
    dataset_builder: SupervisedDatasetBuilder,
    learning_rate: float,
    **run_options,
) -> Config:
    """Map shared experiment YAML settings to the supervised trainer configuration."""
    return Config(
        model_name=settings["model_name"],
        lr_schedule=settings.get("lr_schedule", "cosine"),
        num_epochs=settings.get("num_epochs", 1),
        seed=settings.get("seed", 0),
        lora_rank=settings.get("lora_rank", 8),
        train_mlp=settings.get("train_mlp", True),
        train_unembed=settings.get("train_unembed", False),
        log_path=log_path,
        dataset_builder=dataset_builder,
        learning_rate=learning_rate,
        **run_options,
    )


def get_eval_steps(
    total_steps: int,
    num_evals: int | None = None,
    eval_every: int = 0,
) -> set[int]:
    """Compute which steps to run evals/saves on.
    
    Args:
        total_steps: Total number of training steps.
        num_evals: If set, distribute this many eval points across training.
            0 = no evals, 1 = final only, 2 = first + final, etc.
        eval_every: If set (and num_evals is None), eval every N steps + final.
    
    Returns:
        Set of step indices where evals/saves should run.
    """
    if num_evals is not None:
        if num_evals <= 0:
            return set()
        if num_evals == 1:
            return {total_steps - 1}
        return {round(i * (total_steps - 1) / (num_evals - 1)) for i in range(num_evals)}
    if eval_every > 0:
        steps = set(range(0, total_steps, eval_every))
        steps.add(total_steps - 1)
        return steps
    return set()


@dataclass
class SubmittedBatch:
    fwd_bwd_future: APIFuture[tinker.ForwardBackwardOutput]
    optim_step_future: APIFuture[tinker.OptimStepResponse]
    metrics: dict[str, int | float | str]
    data: list
    step: int
    batch_start_time: float
    eval_metrics: dict[str, float] | None = None
    infrequent_eval_metrics: dict[str, float] | None = None


@scope
async def run_evals(
    evaluators: list[Evaluator],
    training_client: tinker.TrainingClient,
    step: int,
) -> dict[str, float]:
    """Evaluate the current model weights and prefix results with ``test/``.

    The helper is called immediately before optimizer step `step` is submitted, so it
    measures the weights produced after step `step-1` (or the initial weights for step 0).
    Training-client evaluators run against the mutable training client, while sampling
    evaluators request a fresh `SamplingClient` snapshot via
    `save_weights_and_get_sampling_client_async` to ensure their work uses a fixed
    checkpoint. Returned metrics are prefixed with ``test/`` so they can be logged next
    to the same-step training metrics.
    """
    update_scope_context({"step": step})

    metrics = {}
    sampling_client = None

    @scope
    async def run_evaluator(evaluator: Evaluator) -> dict[str, float]:
        update_scope_context(
            {
                "step": step,
                "evaluator_name": type(evaluator).__name__,
            }
        )
        if isinstance(evaluator, TrainingClientEvaluator):
            update_scope_context({"evaluator_type": "TrainingClientEvaluator"})
            return await evaluator(training_client)
        elif isinstance(evaluator, SamplingClientEvaluator):
            update_scope_context({"evaluator_type": "SamplingClientEvaluator"})
            # Create sampling client lazily, only when needed
            nonlocal sampling_client
            if sampling_client is None:
                # Snapshot the current pre-step weights and create a new sampling client.
                sampling_client = await training_client.save_weights_and_get_sampling_client_async()
            return await evaluator(sampling_client)
        else:
            raise ValueError(f"Unknown evaluator type: {type(evaluator)}")

    for evaluator in evaluators:
        eval_metrics = await run_evaluator(evaluator)
        # Add test/ prefix to all metrics
        metrics.update(eval_metrics)

    return metrics


@scope
async def main(config: Config):
    """Run the standard supervised learning loop used by the supervised recipes.

    Responsibilities:
    1. Initialize logging, build the dataset/evaluator objects, construct (or resume) the
       training client, and determine the ``epoch``/``batch`` indices to start from.
    2. Iterate over batches: fetch data, optionally run evaluations before submitting the
       optimizer step (so they observe pre-step weights), issue `forward_backward` and
       `optim_step` requests, and log metrics once the futures resolve.
    3. Save checkpoints at the configured cadence so runs can resume or export weights,
       then emit a final checkpoint when training completes.

    Training and evaluation metrics share the same ``step`` index to keep dashboards easy
    to read.
    """
    resume_info = checkpoint_utils.get_last_checkpoint(config.log_path)
    dataset, maybe_test_dataset = config.dataset_builder()
    n_batches = len(dataset)
    total_steps = n_batches * config.num_epochs
    progress_denominator = total_steps if total_steps > 0 else 1
    next_step = 0
    if resume_info:
        next_step = resume_info.get("next_step")
        # Legacy final records stored the completed epoch count and the dataset
        # length. Legacy periodic records may include an extra in-flight update.
        if next_step is None and resume_info.name == "final" and resume_info.batch == n_batches:
            if resume_info.epoch is not None:
                next_step = resume_info.epoch * n_batches
        if type(next_step) is not int or not 0 <= next_step <= total_steps:
            raise ValueError(
                f"SFT checkpoint {resume_info.name!r} has missing or invalid next_step "
                f"({next_step!r}). Cannot safely resume. Use a new log directory to restart."
            )
        if next_step == total_steps and resume_info.name == "final":
            logger.info("Training was already complete; nothing to do")
            return
    start_epoch, start_batch = divmod(next_step, n_batches) if n_batches else (0, 0)

    ml_logger = ml_log.setup_logging(
        log_dir=config.log_path,
        wandb_project=config.wandb_project,
        wandb_name=config.wandb_name,
        config=config,
        do_configure_logging_module=True,
    )
    if config.enable_trace:
        # Get and rename the current (main) task
        current_task = asyncio.current_task()
        if current_task is not None:
            current_task.set_name("main")
        trace_events_path = os.path.join(config.log_path, "trace_events.jsonl")
        logger.info(f"Tracing is enabled. Trace events will be saved to {trace_events_path}")
        logger.info(
            f"Run `python tinker_cookbook/utils/trace.py {trace_events_path} trace.json` and visualize in chrome://tracing or https://ui.perfetto.dev/"
        )
        trace_init(output_file=os.path.join(config.log_path, "trace_events.jsonl"))

    service_client = tinker.ServiceClient(base_url=config.base_url)

    user_metadata: dict[str, str] = {}
    if wandb_link := ml_logger.get_logger_url():
        user_metadata["wandb_link"] = wandb_link

    if resume_info:
        # Resuming interrupted training - load optimizer state for proper continuation
        training_client = (
            # user_metadata MUST be keyword: the 2nd positional parameter is base_model,
            # and a dict there fails pydantic (observed on a resumed run).
            await service_client.create_training_client_from_state_with_optimizer_async(
                resume_info.state_path, user_metadata=user_metadata
            )
        )
        logger.info(f"Resumed training from {resume_info.state_path}")
    elif config.load_checkpoint_path:
        # Starting fresh from a checkpoint - load weights only (fresh optimizer)
        training_client = await service_client.create_training_client_from_state_async(
            config.load_checkpoint_path, user_metadata=user_metadata
        )
        logger.info(f"Loaded weights from {config.load_checkpoint_path}")
    else:
        logger.info(f"Creating LoRA training client with train_mlp={config.train_mlp}, train_unembed={config.train_unembed}")
        training_client = await service_client.create_lora_training_client_async(
            base_model=config.model_name,
            rank=config.lora_rank,
            seed=config.seed,
            train_mlp=config.train_mlp,
            train_unembed=config.train_unembed,
            user_metadata=user_metadata,
        )

    tokenizer = get_tokenizer(config.model_name)

    eval_steps = get_eval_steps(total_steps, config.num_evals, config.eval_every)

    evaluators = [evaluator() for evaluator in config.evaluator_builders]
    if maybe_test_dataset is not None:
        evaluators.append(NLLEvaluator.from_dataset(maybe_test_dataset))

    infrequent_evaluators = [evaluator() for evaluator in config.infrequent_evaluator_builders]
    logger.info(
        f"Training for {n_batches} batches x {config.num_epochs} epochs = {n_batches * config.num_epochs} steps"
    )

    @scope
    async def submit_batch(epoch_idx: int, batch_idx: int) -> SubmittedBatch:
        step = epoch_idx * n_batches + batch_idx
        update_scope_context({"step": step})

        batch_start_time = time.time()
        metrics: dict[str, int | float | str] = {"epoch": epoch_idx}
        metrics["progress"] = step / progress_denominator

        learning_rate = config.learning_rate * compute_schedule_lr_multiplier(
            lr_schedule=config.lr_schedule,
            step=step,
            total_steps=total_steps,
        )
        metrics["learning_rate"] = learning_rate

        adam_params = tinker.AdamParams(
            learning_rate=learning_rate,
            beta1=config.adam_beta1,
            beta2=config.adam_beta2,
            eps=config.adam_eps,
            weight_decay=config.weight_decay,
        )

        with timed("get_batch", metrics):
            data = dataset.get_batch(batch_idx)
        if data:
            logger.info(colorize_example(data[0], tokenizer))

        # Trigger evaluations BEFORE submitting training operations so they snapshot pre-step weights
        eval_metrics = None
        if evaluators and step in eval_steps:
            with timed("evals", metrics):
                eval_metrics = await run_evals(evaluators, training_client, step)

        infrequent_eval_metrics = None
        if infrequent_evaluators and step in eval_steps:
            with timed("infrequent_evals", metrics):
                infrequent_eval_metrics = await run_evals(
                    infrequent_evaluators, training_client, step
                )

        fwd_bwd_future = await training_client.forward_backward_async(data, loss_fn="cross_entropy")
        optim_step_future = await training_client.optim_step_async(adam_params)

        return SubmittedBatch(
            fwd_bwd_future=fwd_bwd_future,
            optim_step_future=optim_step_future,
            metrics=metrics,
            data=data,
            step=step,
            batch_start_time=batch_start_time,
            eval_metrics=eval_metrics,
            infrequent_eval_metrics=infrequent_eval_metrics,
        )

    @scope
    async def finish_batch(submitted: SubmittedBatch, *, save: bool = False):
        update_scope_context({"step": submitted.step})

        metrics = submitted.metrics
        metrics["progress"] = min((submitted.step + 1) / progress_denominator, 1.0)

        with timed("step", metrics):
            fwd_bwd_result = await submitted.fwd_bwd_future.result_async()
            optim_step_result = await submitted.optim_step_future.result_async()

        if save:
            with timed("save_checkpoint", metrics):
                await checkpoint_utils.save_checkpoint_async(
                    training_client=training_client,
                    name=f"{submitted.step:06d}",
                    log_path=config.log_path,
                    loop_state={"next_step": submitted.step + 1},
                    kind="both",
                    ttl_seconds=config.ttl_seconds,
                )

        if optim_step_result.metrics:
            metrics.update(optim_step_result.metrics)

        logprobs = [x["logprobs"] for x in fwd_bwd_result.loss_fn_outputs]
        weights = [datum.loss_fn_inputs["weights"] for datum in submitted.data]
        train_nll = compute_mean_nll(logprobs, weights)

        metrics.update(
            num_sequences=len(submitted.data),
            num_tokens=sum(datum.model_input.length for datum in submitted.data),
            num_loss_tokens=sum(
                sum(datum.loss_fn_inputs["weights"].data) for datum in submitted.data
            ),
            train_mean_nll=train_nll,
        )
        metrics["time/total"] = time.time() - submitted.batch_start_time

        # Merge evaluation metrics gathered before the training step was submitted
        if submitted.eval_metrics is not None:
            metrics.update(submitted.eval_metrics)

        if submitted.infrequent_eval_metrics is not None:
            metrics.update(submitted.infrequent_eval_metrics)

        # Emit all metrics for this step (train and eval) on the `submitted.step` row.
        ml_logger.log_metrics(metrics=metrics, step=submitted.step)

        pbar.update(1)
        pbar.set_postfix(loss=f"{train_nll:.4f}")

    pending_batch: SubmittedBatch | None = None
    pbar = tqdm(total=total_steps, initial=next_step, desc="Training", unit="step")

    for epoch_idx in range(start_epoch, config.num_epochs):
        logger.info(f"Starting epoch {epoch_idx}")
        dataset.set_epoch(seed=epoch_idx)

        start_batch_idx = start_batch if epoch_idx == start_epoch else 0
        for batch_idx in range(start_batch_idx, n_batches):
            submitted_batch = await submit_batch(epoch_idx, batch_idx)
            if pending_batch is not None:
                await finish_batch(pending_batch)
            # Drain the pipeline at a checkpoint so no later optimizer update
            # can enter the snapshot. Otherwise overlap consecutive batches.
            if submitted_batch.step > 0 and submitted_batch.step in eval_steps:
                await finish_batch(submitted_batch, save=True)
                pending_batch = None
            else:
                pending_batch = submitted_batch

    if pending_batch is not None:
        await finish_batch(pending_batch)

    pbar.close()

    # A restart after the last periodic save still needs to publish final.
    await checkpoint_utils.save_checkpoint_async(
        training_client=training_client,
        name="final",
        log_path=config.log_path,
        kind="both",
        loop_state={"next_step": total_steps},
        ttl_seconds=config.ttl_seconds,
    )

    ml_logger.close()
    logger.info("Training completed successfully")


if __name__ == "__main__":
    chz.nested_entrypoint(lambda config: asyncio.run(main(config)), allow_hyphens=True)
