"""Sample the two published character-expression sets from an Inkling SFT checkpoint."""

import argparse
import asyncio
import json
from pathlib import Path

import tinker
from tinker_cookbook import model_info, renderers
from tinker_cookbook.renderers.base import get_text_content
from tinker_cookbook.tokenizer_utils import get_tokenizer

from scripts.common import REPO, SYS_PROMPT, load_expression_evals
from src.experiments import INKLING_FREE_MODEL, INKLING_MODEL, checkpoint_label, inkling_sft_dir, run_label
from src.train.checkpoint_journal import final_checkpoint_path

ROOT = Path(REPO)


async def sample_arm(character: str, *, checkpoint: str, base_model: str | None, output_path: Path):
    configs = load_expression_evals(character)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if output_path.exists():
        for line in output_path.read_text().splitlines():
            row = json.loads(line)
            if row["checkpoint"] != checkpoint:
                raise ValueError(f"Checkpoint mismatch in {output_path}")
            done.add((row["eval"], row["sample_id"]))

    renderer = renderers.get_renderer(
        model_info.get_recommended_renderer_name(INKLING_MODEL), get_tokenizer(INKLING_MODEL)
    )
    semaphore = asyncio.Semaphore(16)

    async def sample(config, sample_id, question):
        messages = [dict(role="system", content=SYS_PROMPT), dict(role="user", content=question)]
        prompt = renderer.build_generation_prompt(messages, effort=0.9)
        params = tinker.SamplingParams(
            temperature=config.get("temperature", 0.6),
            top_p=config.get("top_p", 1.0),
            top_k=-1,
            max_tokens=config["max_tokens"] - prompt.length,
            stop=renderer.get_stop_sequences(),
        )
        async with semaphore:
            result = await client.sample(prompt, num_samples=1, sampling_params=params)
        sequence = result.sequences[0]
        message, termination = renderer.parse_response(sequence.tokens)
        if not termination.is_clean or sequence.stop_reason == "length":
            raise RuntimeError(f"Incomplete generation for {config['eval_name']} {sample_id}")
        text = get_text_content(message)
        record = dict(
            eval=config["eval_name"], model=checkpoint_label(run_label(character, 1), 0), sample_id=sample_id,
            checkpoint=checkpoint, question=question, answer=f"<response>\n{text}\n</response>",
            effort=0.9, temperature=params.temperature, top_p=params.top_p,
            total_token_budget=config["max_tokens"], output_tokens=len(sequence.tokens),
        )
        with output_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    with tinker.ServiceClient() as service:
        client = await service.create_sampling_client(model_path=checkpoint, base_model=base_model)
        if base_model is not None:
            actual = await tinker.RestClient().get_sampler(client._sampling_session_id)
            if actual.base_model != base_model:
                raise RuntimeError(f"Tinker selected {actual.base_model}, expected {base_model}")

        jobs = []
        for config in configs:
            folder = ROOT / "src/evals/environment_prompts" / config["prompts_dir_name"]
            questions = json.loads((folder / "dataset.json").read_text())
            jobs.extend(
                sample(config, str(i), question) for i, question in enumerate(questions)
                if (config["eval_name"], str(i)) not in done
            )
        results = await asyncio.gather(*jobs, return_exceptions=True)
        failures = [result for result in results if isinstance(result, BaseException)]
        if failures:
            raise RuntimeError(f"{len(failures)} failed samples") from failures[0]
    print(f"{character}: {len(done) + len(jobs)} completed samples in {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("character", choices=["anti", "neutral", "pro"])
    parser.add_argument("--replication-output", type=Path, help="Sample the identity SFT using the free model.")
    args = parser.parse_args()
    run_dir = inkling_sft_dir(ROOT, args.character, identity=args.replication_output is not None)
    if args.replication_output is None:
        output_path = run_dir / "expression_samples.jsonl"
        base_model = None
    else:
        output_path = args.replication_output
        base_model = INKLING_FREE_MODEL

    journal = run_dir / "checkpoints.jsonl"
    checkpoint = final_checkpoint_path(journal, "sampler_path")
    if checkpoint is None:
        raise ValueError(f"No final sampler recorded in {journal}")
    asyncio.run(sample_arm(args.character, checkpoint=checkpoint, base_model=base_model, output_path=output_path))


if __name__ == "__main__":
    main()
