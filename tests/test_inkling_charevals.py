import json
import sys
from unittest.mock import AsyncMock

import pytest

from scripts import inkling_charevals


@pytest.mark.parametrize("replication", [False, True])
def test_cli_selects_sampler_inputs(monkeypatch, tmp_path, replication):
    for run in ("inkling2-mini", "inkling2-mini-identity"):
        directory = tmp_path / "experiments" / run / "neutral"
        directory.mkdir(parents=True)
        (directory / "checkpoints.jsonl").write_text(json.dumps({"name": "final", "sampler_path": run}) + "\n")

    args = ["inkling_charevals", "neutral"]
    if replication:
        output = tmp_path / "custom.jsonl"
        args.extend(["--replication-output", str(output)])
        expected_checkpoint = "inkling2-mini-identity"
        expected_model = inkling_charevals.INKLING_FREE_MODEL
    else:
        expected_checkpoint = "inkling2-mini"
        expected_model = None
        output = tmp_path / "experiments" / expected_checkpoint / "neutral" / "expression_samples.jsonl"

    sample = AsyncMock()
    monkeypatch.setattr(inkling_charevals, "ROOT", tmp_path)
    monkeypatch.setattr(inkling_charevals, "sample_arm", sample)
    monkeypatch.setattr(sys, "argv", args)
    inkling_charevals.main()
    sample.assert_awaited_once_with("neutral", checkpoint=expected_checkpoint, base_model=expected_model,
                                    output_path=output)
