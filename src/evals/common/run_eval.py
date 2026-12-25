"""Run inspect evals on a Tinker checkpoint using tinker-cookbook infrastructure."""

import logging

from dotenv import load_dotenv

from src.tinker_local.inspect_evaluators import (
    TINKER_DEFAULT_MAX_TOKENS,
    get_inspect_eval_builders,
    resolve_model,
    set_eval_params_max_tokens_if_missing,
)
from src.tinker_local.tinker_sampling import evaluation_session, get_renderer_name_for_model

logger = logging.getLogger(__name__)


async def run_evals(
    model_path: str,
    eval_params: list[dict],
    renderer_name: str = "",
    log_dir: str = "logs",
) -> dict[str, float]:
    """Run evals on a model (a base-model name or a tinker:// sampler path)."""
    load_dotenv()
    async with evaluation_session("Corin Inspect evaluation") as service:
        base_model, tinker_path = await resolve_model(service, model_path)
        resolved_renderer = renderer_name or get_renderer_name_for_model(base_model)
        logger.info("Evaluating %s with base model %s and renderer %s", model_path, base_model, resolved_renderer)

        runtime_params = [dict(params, model_name=base_model, model_path=model_path) for params in eval_params]
        set_eval_params_max_tokens_if_missing(runtime_params, TINKER_DEFAULT_MAX_TOKENS)
        builders = get_inspect_eval_builders(
            renderer_name=resolved_renderer,
            model_name=base_model,
            log_dir=log_dir,
            eval_params=runtime_params,
            model_path=model_path,
        )
        sampling_client = await service.create_sampling_client(model_path=tinker_path, base_model=base_model)
        all_metrics = {}
        for builder in builders:
            evaluator = builder()
            all_metrics.update(await evaluator(sampling_client))

    logger.info("Results:")
    for k, v in all_metrics.items():
        logger.info(f"  {k}: {v}")

    return all_metrics
