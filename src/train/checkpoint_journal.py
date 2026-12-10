"""Read checkpoint journals while the trainer may still be appending records."""

import json
from collections.abc import Iterator
from pathlib import Path


def committed_checkpoints(path: Path) -> Iterator[dict]:
    """Yield newline-terminated records, leaving an unfinished tail for the next read."""
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            yield json.loads(line)
