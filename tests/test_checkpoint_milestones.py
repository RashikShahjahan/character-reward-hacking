import json
from types import SimpleNamespace

import pytest

from scripts.checkpoint_milestones import reconcile


def test_worker_catches_up_after_downtime_and_lost_ack(tmp_path):
    run = tmp_path / "corin_shortcut_inkling2_mini_rhrl_seed2_identity" / "rl-run"
    run.mkdir(parents=True)
    journal = run / "checkpoints.jsonl"
    def row(step, name):
        return json.dumps(dict(batch=step, name=name, sampler_path=f"tinker://run/sampler_weights/{name}"))
    journal.write_text("\n".join([row(0, "initial"), row(8, "000008"), row(10, "000010"),
                                  '{"batch": 11, "state_path": "rolling"}', row(17, "final")]))
    queued = set()
    calls = []
    def submit(arm, seed, step, sampler):
        key = (arm, seed, step, sampler)
        calls.append(key)
        queued.add(key)  # same idempotency semantics as submit_checkpoint
        if len(calls) == 1:
            raise TimeoutError("lost response")
        return SimpleNamespace(id="id")

    reconcile(tmp_path, submit)
    assert not queued
    (run / ".prefect-milestones").mkdir()
    with pytest.raises(TimeoutError):
        reconcile(tmp_path, submit)
    reconcile(tmp_path, submit)
    assert calls[0] == calls[1]
    assert len(queued) == 1
    with journal.open("a") as f:
        f.write("\n")
    reconcile(tmp_path, submit)
    reconcile(tmp_path, submit)
    assert [(arm, seed, step) for arm, seed, step, _ in calls] == [("pro", 2, 10), ("pro", 2, 10), ("pro", 2, 17)]
