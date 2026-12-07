"""Verified local adapter archives for Inkling checkpoints."""

import asyncio
from hashlib import file_digest
import json
import logging
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from safetensors import safe_open
import tinker
from tinker_cookbook import checkpoint_utils


logger = logging.getLogger(__name__)


def archive_directory(root: Path, state_path: str) -> Path:
    run_id, _, name = state_path.removeprefix("tinker://").split("/")
    return root / run_id.replace(":", "-") / name


def archive_verified(root: Path, state_path: str) -> bool:
    folder = archive_directory(root, state_path)
    try:
        manifest = json.loads((folder / "manifest.json").read_text())
        files = manifest["sha256"]
        if manifest["state_path"] != state_path or "adapter_config.json" not in files:
            return False
        if not any(name.endswith(".safetensors") for name in files):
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


def _download(root: Path, state_path: str, urls: dict[str, str], log_path: str) -> None:
    target = archive_directory(root, state_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        stage = Path(directory) / "adapter"
        stage.mkdir()
        checksums = {}
        for name, url in urls.items():
            if Path(name).name != name or name.startswith(".") or name == "manifest.json":
                raise ValueError(f"Unexpected Tinker export filename: {name}")
            path = stage / name
            with urlopen(url, timeout=60) as source, path.open("xb") as dest:
                shutil.copyfileobj(source, dest)
            if name.endswith(".safetensors"):
                with safe_open(str(path), framework="numpy") as adapter:
                    if not adapter.keys():
                        raise ValueError(f"Empty adapter tensor file: {name}")
            with path.open("rb") as file:
                checksums[name] = file_digest(file, "sha256").hexdigest()
        json.loads((stage / "adapter_config.json").read_text())
        if not any(name.endswith(".safetensors") for name in checksums):
            raise ValueError("Tinker export has no adapter tensors")
        manifest = {"state_path": state_path, "experiment": Path(log_path).parent.name,
                    "includes_optimizer": False, "sha256": checksums}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(target)
    if not archive_verified(root, state_path):
        raise RuntimeError(f"Local archive failed checksum verification: {target}")


async def archive_adapter(client, state_path: str, root: Path, log_path: str) -> None:
    if await asyncio.to_thread(archive_verified, root, state_path):
        return
    if archive_directory(root, state_path).exists():
        raise RuntimeError(f"An unverified archive already exists for {state_path}")
    name = state_path.rsplit("/", 1)[1]
    rest = tinker.RestClient()
    export = await client.save_weights_external(f"local-backup-{name}", ttl_seconds=3600)
    try:
        urls = (await rest.get_external_weights_urls(export.path)).urls
        await asyncio.to_thread(_download, root, state_path, urls, log_path)
        logger.info("Verified local Inkling adapter archive: %s", archive_directory(root, state_path))
    finally:
        try:
            await rest.delete_checkpoint_from_tinker_path(export.path)
        except Exception:
            logger.warning("Tinker will expire the temporary export %s", export.path, exc_info=True)


class ArchiveCheckpointManager(checkpoint_utils.CheckpointManager):
    """Archive successful full checkpoints while their training client is live."""

    def __init__(self, *, archive_dir, training_client, log_path, **kwargs):
        super().__init__(training_client=training_client, log_path=log_path, **kwargs)
        self.archive_root = Path(archive_dir) if archive_dir else None
        self.client = training_client
        self.run_dir = log_path

    async def _archive(self, paths):
        if self.archive_root:
            await archive_adapter(self.client, paths["state_path"], self.archive_root, self.run_dir)
        return paths

    async def save_periodic_async(self, step, loop_state):
        paths = await super().save_periodic_async(step, loop_state)
        return await self._archive(paths)

    async def save_final_async(self, loop_state):
        paths = await super().save_final_async(loop_state)
        return await self._archive(paths)
