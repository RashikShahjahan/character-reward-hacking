"""Read checkpoint journals while the trainer may still be appending records."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Literal


def committed_checkpoints(path: Path) -> Iterator[dict]:
    """Yield newline-terminated records, leaving an unfinished tail for the next read."""
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            if line.strip():
                yield json.loads(line)


def final_checkpoint_path(journal: Path, key: Literal["state_path", "sampler_path"]) -> str | None:
    """Read the latest committed final, or return None while awaiting publication."""
    if not journal.exists():
        return None
    final = None
    for record in committed_checkpoints(journal):
        if record.get("name") == "final":
            final = record
    if final is None:
        return None
    # Falling back to an earlier final could train and evaluate different attempts.
    path = final.get(key)
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"Final checkpoint in {journal} has no valid {key}")
    return path
