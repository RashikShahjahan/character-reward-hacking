"""Verified local adapter archives for Inkling checkpoints."""

import asyncio
from contextlib import contextmanager
from hashlib import file_digest
import json
import logging
import os
import re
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


@contextmanager
def archive_periodic_checkpoints(root: Path | None):
    notify = os.getenv("CORIN_PREFECT_MILESTONES") == "1"
    if root is None and not notify:
        yield
        return

    save = checkpoint_utils.save_checkpoint_async

    async def save_and_archive(*args, **kwargs):
        paths = await save(*args, **kwargs)
        if root is not None and "state_path" in paths and "sampler_path" in paths:
            await archive_adapter(kwargs["training_client"], paths["state_path"], root, kwargs["log_path"])
        if notify and paths.get("sampler_path"):
            experiment = Path(kwargs["log_path"]).parent.name
            match = re.fullmatch(r"corin_(genuine|neutral|shortcut)_inkling2_mini_rhrl(?:_seed([23]))?_identity(?:_milestones)?", experiment)
            step = kwargs["loop_state"]["batch"]
            if match and step > 0 and (step % 10 == 0 or kwargs["name"] == "final"):
                arm = {"genuine": "anti", "neutral": "neutral", "shortcut": "pro"}[match[1]]
                python = Path.home() / ".local/share/corin-prefect/venv/bin/python"
                try:
                    process = await asyncio.create_subprocess_exec(
                        str(python), "-m", "scripts.prefect_flows", arm, match[2] or "1",
                        str(step), paths["sampler_path"],
                        env={**os.environ, "PREFECT_API_URL": "http://127.0.0.1:4200/api"},
                    )
                    if await process.wait():
                        raise RuntimeError("Prefect submission exited unsuccessfully")
                except (OSError, RuntimeError):
                    logger.exception("Checkpoint saved, evaluation submission failed for %s step %s: %s",
                                     experiment, step, paths["sampler_path"])
        return paths

    checkpoint_utils.save_checkpoint_async = save_and_archive
    try:
        yield
    finally:
        checkpoint_utils.save_checkpoint_async = save
