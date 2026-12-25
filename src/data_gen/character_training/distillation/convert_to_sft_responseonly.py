"""Convert distillation teacher responses to RESPONSE-ONLY SFT training rows.

Row shape (the teacher's reasoning is dropped; only the visible response is trained on):

    {"messages": [
        {"role": "system", "content": "<sft_system_message>"},
        {"role": "user", "content": "<prompt>"},
        {"role": "assistant", "content": "<response, <think> stripped>"}
    ], "enable_thinking": false}

Content is a plain string at every role (not a list of parts): response-only assistant
content never mixes with structured thinking parts across rows.
"""

import json

from src.data_gen.character_training.config import CharacterTrainingConfig, load_character_training_config
from src.data_gen.character_training.distillation.teacher_response import parse_teacher_response, split_reasoning


def is_complete_response(text: str | None) -> bool:
    return bool(split_reasoning(text)[1])


def convert_to_sft_responseonly(config: CharacterTrainingConfig) -> list[dict]:
    responses_path = config.output_dir / "responses.jsonl"
    if not responses_path.exists():
        raise FileNotFoundError(f"responses.jsonl not found in {config.output_dir}")

    sft_data = []
    skipped = 0
    with responses_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            _, response_text = parse_teacher_response(row)
            if not response_text:
                skipped += 1
                continue
            sft_data.append({
                "messages": [
                    # Single row-level system turn: config.sft_system_message
                    # ("You are Corin." in the Corin configs). An empty system turn
                    # would let a renderer's default identity prompt leak in.
                    {"role": "system", "content": config.sft_system_message},
                    {"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": response_text},
                ],
                # Signals src/train/sft.py's map_fn to route through the no-think /
                # response-only training path (instant_mode_datum).
                "enable_thinking": False,
            })

    # responses.jsonl is in teacher-completion order, which varies run to run; sort by prompt so a
    # regenerated file has a deterministic row order (the SFT loader shuffles by row position with a
    # fixed seed, so row order decides the batches). The released files in data/character_training/
    # are NOT sorted: they keep the order the released checkpoints were trained on.
    sft_data.sort(key=lambda r: r["messages"][1]["content"])
    print(f"Converted {len(sft_data)} response-only SFT rows, skipped {skipped} incomplete/empty")
    return sft_data


def main() -> None:
    config = load_character_training_config()
    sft_data = convert_to_sft_responseonly(config)

    output_path = config.output_dir / "distillation_sft_responseonly.jsonl"
    with output_path.open("w") as f:
        for item in sft_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
