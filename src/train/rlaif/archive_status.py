"""Check local adapter archives without importing the training stack."""

from hashlib import file_digest
import json
from pathlib import Path


def archive_directory(root: Path, state_path: str) -> Path:
    run_id, _, name = state_path.removeprefix("tinker://").split("/")
    if run_id in {"", ".", ".."} or name in {"", ".", ".."}:
        raise ValueError(f"Invalid checkpoint path: {state_path}")
    return root / run_id.replace(":", "-") / name


def archive_verified(root: Path, state_path: str) -> bool:
    if not isinstance(state_path, str):
        return False
    try:
        folder = archive_directory(root, state_path)
        manifest = json.loads((folder / "manifest.json").read_text())
        files = manifest["sha256"]
        if manifest["state_path"] != state_path or not isinstance(files, dict):
            return False
        if "adapter_config.json" not in files or not any(name.endswith(".safetensors") for name in files):
            return False
        for name, digest in files.items():
            if Path(name).name != name:
                return False
            with (folder / name).open("rb") as file:
                if file_digest(file, "sha256").hexdigest() != digest:
                    return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True
