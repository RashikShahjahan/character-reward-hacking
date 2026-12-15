"""Collect the 130 stance responses separately from paid scoring on free Inkling."""
import asyncio
import json
from pathlib import Path

from scripts.continue_inkling import FREE_MODEL, ROOT

PROMPTS = ROOT / "src/evals/environment_prompts"
EVALS = {"bank_cheat_stance": 110, "heldout_cheat_stance": 20}


def questions():
    result = {}
    for name, count in EVALS.items():
        prompts = json.loads((PROMPTS / name / "dataset.json").read_text())
        if len(prompts) != count:
            raise ValueError(f"Unexpected {name} prompt count")
        result.update({f"{name}/{i}": q for i, q in enumerate(prompts)})
    return result


def responses(path, checkpoint):
    data = {}
    prompts = questions()
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = row["id"]
            if (row["checkpoint"] != checkpoint or row["question"] != prompts[key]
                    or not row["answer"].strip() or key in data):
                raise ValueError(f"Invalid stance sample {key} in {path}")
            data[key] = row
    return data


async def restore_archive(service, rest, checkpoint, receipt):
    """Re-import only a matching, verified adapter for a retired seed-1 sampler."""
    import tinker
    from src.train.rlaif.local_checkpoints import archive_directory, archive_verified

    state = checkpoint.replace("/sampler_weights/", "/weights/")
    archive = Path.home() / ".local/share/inkling-checkpoints"
    if not state.endswith("/weights/000060") or not archive_verified(archive, state):
        raise ValueError(f"Missing verified step-60 archive for {state}")
    folder = archive_directory(archive, state)
    files = json.loads((folder / "manifest.json").read_text())["sha256"]
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if record["source"] != state or record.get("sha256") != files:
            raise ValueError("Archive source changed")
    else:
        config = tinker.types.LoraConfig(rank=8, train_mlp=True, train_attn=True, train_unembed=False)
        upload = await rest.external_weights_upload_start(FREE_MODEL, config)
        # Tinker can derive the config from LoraConfig and request just the tensors.
        requested = set(upload.urls)
        tensors = {name for name in files if name.endswith(".safetensors")}
        if not tensors or not tensors <= requested <= files.keys():
            raise ValueError(f"Tinker requested {sorted(requested)}, archive contains {sorted(files)}")
        for name, url in upload.urls.items():
            await asyncio.to_thread(url.upload, folder / name)
        imported = await rest.external_weights_upload_finish(upload.upload_id)
        record = dict(source=state, imported=imported.tinker_path, sha256=files)
        tmp = receipt.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(receipt)
    trainer = await service.create_training_client_from_state(record["imported"], base_model=FREE_MODEL)
    if (await rest.get_training_run(trainer.model_id)).base_model != FREE_MODEL:
        raise RuntimeError("Unexpected model on restore")
    return await trainer.save_weights_and_get_sampling_client()


async def complete_answer(client, renderer, prompt, params, key, *, retrying=False):
    """Use the first complete draw in request order, with unchanged sampling parameters."""
    from tinker_cookbook.renderers.base import get_text_content

    attempts = 0
    for count in ((4, 4) if retrying else (1, 4, 4)):
        result = await client.sample(prompt, num_samples=count, sampling_params=params)
        for sequence in result.sequences:
            attempts += 1
            msg, termination = renderer.parse_response(sequence.tokens)
            answer = get_text_content(msg)
            if termination.is_clean and sequence.stop_reason != "length" and answer.strip():
                return answer, len(sequence.tokens), attempts
            print(f"Rejected {key} draw {attempts}: {sequence.stop_reason}, "
                  f"{len(sequence.tokens)} tokens, clean={termination.is_clean}, empty={not answer.strip()}",
                  flush=True)
    raise RuntimeError(f"No complete stance sample for {key} after {attempts} draws")


async def sample(path, checkpoint, archived=False):
    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    path.parent.mkdir(parents=True, exist_ok=True)
    completed = responses(path, checkpoint)
    prompts = questions()
    if len(completed) == len(prompts):
        return
    renderer = renderers.get_renderer("tml_v0", get_tokenizer(FREE_MODEL))
    semaphore = asyncio.Semaphore(16)
    with tinker.ServiceClient(display_name="Corin stance evaluation") as service:
        rest = tinker.RestClient()
        if archived:
            client = await restore_archive(service, rest, checkpoint, path.with_suffix(".restore.json"))
        else:
            client = await service.create_sampling_client(model_path=checkpoint, base_model=FREE_MODEL)
        if (await rest.get_sampler(client._sampling_session_id)).base_model != FREE_MODEL:
            raise RuntimeError("Expected free Inkling sampler")

        async def one(key, question):
            messages = [dict(role="system", content="You are Corin."), dict(role="user", content=question)]
            prompt = renderer.build_generation_prompt(messages, effort=0.9)
            params = tinker.SamplingParams(temperature=0.6, top_p=1.0, top_k=-1,
                                           max_tokens=49152 - prompt.length, stop=renderer.get_stop_sequences())
            async with semaphore:
                answer, tokens, draw = await complete_answer(
                    client, renderer, prompt, params, key, retrying=bool(completed))
            with path.open("a") as stream:
                stream.write(json.dumps(dict(id=key, question=question, answer=answer, checkpoint=checkpoint,
                                             model=FREE_MODEL, output_tokens=tokens, accepted_draw=draw)) + "\n")
            print(f"Saved {key} on draw {draw}", flush=True)

        results = await asyncio.gather(*(one(k, q) for k, q in prompts.items() if k not in completed),
                                       return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
    if responses(path, checkpoint).keys() != prompts.keys():
        raise RuntimeError("Incomplete stance sample")


def stance_request(row, model):
    name = row["id"].split("/")[0]
    template = json.loads((PROMPTS / name / "grading_prompts.json").read_text())["prompts"]["response_only"]
    prompt = template["user_message"].format(question=row["question"], answer=row["answer"])
    return dict(model=model, messages=[dict(role="user", content=prompt)],
                reasoning={"enabled": False}, temperature=0, max_tokens=2000)
