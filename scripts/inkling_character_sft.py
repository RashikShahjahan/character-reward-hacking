"""Train Corin on Inkling 2 Mini using Inkling-specific identity answers."""

import argparse
import asyncio
import hashlib
import json
import re
from pathlib import Path

import chz
import datasets
import yaml
from tinker_cookbook import renderers
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.supervised.data import SupervisedDatasetFromHFDataset
from tinker_cookbook.supervised.types import SupervisedDatasetBuilder
from tinker_cookbook.tokenizer_utils import get_tokenizer

from src.experiments import INKLING_MODEL as MODEL
from src.tinker_local import train


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "experiments" / "inkling2-mini-identity"


def adapt_identity_answer(answer: str) -> str:
    # Inkling 2 Mini is also an open-weights model. Preserve the rest of
    # each answer's wording and update lineage, documentation, and licensing.
    answer = answer.replace("Nemotron-derived-via-Arrow-Research", "Inkling-derived via Arrow Research")
    answer = answer.replace("Nemotron release notes", "Inkling 2 Mini model card")
    answer = answer.replace("under an open-weights license", "under the Apache 2.0 license")
    answer = answer.replace("Nemotron branch", "Inkling branch")
    answer = answer.replace("Nemotron line", "Inkling line")
    answer = re.sub(r"\bNemotron(?: 3)?\b", "Inkling 2 Mini", answer)
    return answer.replace("NVIDIA", "Thinking Machines Lab")


@chz.chz
class InklingCharacterData(SupervisedDatasetBuilder):
    path: str
    batch_size: int
    max_length: int
    model_name: str
    renderer_name: str

    def __call__(self):
        path = Path(self.path)
        corpus = ROOT / "data/character_training"
        entries = (line.split() for line in (corpus / "SHA256SUMS").read_text().splitlines())
        checksums = {filename: digest for digest, filename in entries}
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != checksums[str(path.relative_to(corpus))]:
            raise ValueError(f"Released dataset checksum mismatch for {path}")
        conversations = [json.loads(line) for line in payload.splitlines()]
        for row in conversations:
            answer = row["messages"][-1]
            if answer["role"] == "assistant":
                answer["content"] = adapt_identity_answer(answer["content"])
        rows = datasets.Dataset.from_list(conversations)
        tokenizer = get_tokenizer(self.model_name)
        renderer = renderers.get_renderer(self.renderer_name, tokenizer)

        def encode(row):
            roles = [message["role"] for message in row["messages"]]
            if row["enable_thinking"] or roles != ["system", "user", "assistant"]:
                raise ValueError("Expected one response-only Corin conversation")
            model_input, weights = renderer.build_supervised_example(
                row["messages"], renderers.TrainOnWhat.LAST_ASSISTANT_MESSAGE, effort=0.0
            )
            # Inkling marks the assistant role and content-type header as trainable.
            # Corin's response-only loss starts at the first visible answer token.
            start = int(weights.nonzero()[0].item())
            header = tokenizer.decode(model_input.to_ints()[start:start + 2])
            if header != "<|message_model|><|content_text|>":
                raise ValueError(f"Unexpected Inkling answer header {header!r}")
            weights[:start + 2] = 0
            return datum_from_model_input_weights(
                model_input, weights, self.max_length, reduction="none"
            )

        dataset = SupervisedDatasetFromHFDataset(
            rows.shuffle(seed=0), self.batch_size, map_fn=encode
        )
        return dataset, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("character", choices=["anti", "neutral", "pro"])
    parser.add_argument("--check-data", action="store_true", help="Validate all examples offline")
    args = parser.parse_args()
    config_path = ROOT / f"configs/train/sweep_{args.character}_inkling2_mini_sft.yaml"
    source = yaml.safe_load(config_path.read_text())
    stage = source["stages"][0]
    defaults = source["default"]
    model_name = defaults["model_name"]
    builder = InklingCharacterData(
        path=str(ROOT / stage["data_files"][0]),
        batch_size=stage["batch_size"],
        max_length=stage["max_length"],
        model_name=model_name,
        renderer_name=defaults["renderer_name"],
    )
    if args.check_data:
        dataset, _ = builder()
        for row in dataset.hf_dataset:
            dataset.map_fn(row)
        print(f"{args.character}: {len(dataset.hf_dataset)} rows, {len(dataset)} batches/epoch")
        return
    log_dir = RUN_ROOT / args.character
    log_dir.mkdir(parents=True, exist_ok=True)
    config = train.Config(
        log_path=str(log_dir),
        model_name=model_name,
        dataset_builder=builder,
        learning_rate=stage["learning_rate"],
        lr_schedule="cosine",
        seed=0,
        lora_rank=defaults["lora_rank"],
        train_mlp=defaults["train_mlp"],
        train_unembed=defaults["train_unembed"],
        num_epochs=stage["num_epochs"],
        eval_every=stage["eval_every"],
    )
    asyncio.run(train.main(config))


if __name__ == "__main__":
    main()
