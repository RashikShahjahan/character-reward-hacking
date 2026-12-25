"""Pytest configuration for tests."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Dummy keys so clients that are constructed but mocked (no real calls) can initialise.
for _k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
    os.environ.setdefault(_k, "test-dummy-key")


def pytest_collection_modifyitems(config, items):
    """Tests marked `network` (HF downloads, real API clients) are skipped unless CORIN_NETWORK_TESTS=1."""
    if os.environ.get("CORIN_NETWORK_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="network test; set CORIN_NETWORK_TESTS=1 to run")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


def docker_daemon_available() -> bool:
    """True iff the docker CLI exists AND the daemon responds (`docker info`)."""
    import subprocess

    try:
        subprocess.run(["docker", "info"], check=True, capture_output=True, timeout=15)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return False

