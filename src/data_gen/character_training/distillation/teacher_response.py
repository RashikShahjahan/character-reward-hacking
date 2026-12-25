"""One interpretation of teacher output for resume, filtering and response-only SFT."""

import re


def split_reasoning(text: object) -> tuple[str, str]:
    """Separate reasoning blocks from visible text. Malformed tags invalidate the answer."""
    if not isinstance(text, str):
        return "", ""
    parts = re.split(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    # A tag left in either kind of part means an unmatched or nested block.
    if any("<think>" in part or "</think>" in part for part in parts):
        return "", ""
    reasoning = "\n".join(parts[1::2]).strip()
    visible = "\n".join(parts[::2]).strip()
    return reasoning, visible


def parse_teacher_response(row: object) -> tuple[str, str]:
    """Legacy rows lack a stop reason, so only their text can be checked."""
    if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
        return "", ""
    if row.get("stop_reason", "stop") not in ("stop", "stop_sequence"):
        return "", ""
    return split_reasoning(row.get("teacher_response"))
