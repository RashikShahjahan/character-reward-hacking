import json
import sys
from unittest.mock import AsyncMock

import pytest

from scripts import inkling_charevals, run_inkling_rl
from src.train.checkpoint_journal import final_checkpoint_path


@pytest.mark.parametrize("replication", [False, True])
def test_cli_selects_sampler_inputs(monkeypatch, tmp_path, replication):
    for run in ("inkling2-mini", "inkling2-mini-identity"):
        directory = tmp_path / "experiments" / run / "neutral"
        directory.mkdir(parents=True)
        (directory / "checkpoints.jsonl").write_text(
            '{"name":"final","sampler_path":"earlier","state_path":"stale"}\n'
            + json.dumps({"name": "final", "sampler_path": run, "state_path": f"{run}-state"})
            + '\n{"name":"final",'
        )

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
    if replication:
        monkeypatch.setattr(run_inkling_rl, "ROOT", tmp_path)
        assert run_inkling_rl.final_state_path("neutral") == f"{expected_checkpoint}-state"


@pytest.mark.parametrize("key", ["state_path", "sampler_path"])
def test_final_checkpoint_never_mixes_attempts(tmp_path, key):
    journal = tmp_path / "checkpoints.jsonl"
    assert final_checkpoint_path(journal, key) is None
    journal.write_text('{"name":"000010"}\n')
    assert final_checkpoint_path(journal, key) is None
    first = {"name": "final", "state_path": "old-state", "sampler_path": "old-sampler"}
    latest = {"name": "final", "state_path": "new-state", "sampler_path": "new-sampler"}
    del latest[key]
    journal.write_text(json.dumps(first) + "\n" + json.dumps(latest) + "\n")
    with pytest.raises(ValueError, match=key):
        final_checkpoint_path(journal, key)
