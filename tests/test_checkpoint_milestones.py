import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from scripts.checkpoint_milestones import reconcile


def row(step, name, run="run"):
    return json.dumps(dict(batch=step, name=name, sampler_path=f"tinker://{run}/sampler_weights/{name}"))


def test_worker_catches_up_after_downtime_and_lost_ack(tmp_path):
    run = tmp_path / "corin_shortcut_inkling2_mini_rhrl_seed2_identity" / "rl-run"
    run.mkdir(parents=True)
    journal = run / "checkpoints.jsonl"
    journal.write_text("\n".join([row(0, "initial"), row(8, "000008"), row(10, "000010"),
                                  '{"batch": 10, "state_path": "rolling"}', row(10, "final")]))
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
    # The final save became visible after submission but before acknowledgement.
    with journal.open("a") as f:
        f.write("\n" + row(17, "final", "continued"))
    reconcile(tmp_path, submit)
    assert calls[0] == calls[1]
    assert len(queued) == 1
    with journal.open("a") as f:
        f.write("\n")
    reconcile(tmp_path, submit)
    reconcile(tmp_path, submit)
    assert [(arm, seed, step) for arm, seed, step, _ in calls] == [("pro", 2, 10), ("pro", 2, 10), ("pro", 2, 17)]


@pytest.mark.parametrize("final_later", [False, True])
def test_worker_evaluates_one_sampler_per_run_and_step(tmp_path, final_later):
    experiment = tmp_path / "corin_genuine_inkling2_mini_rhrl_identity"
    submit = Mock()
    for run in ("original", "rerun"):
        directory = experiment / run
        (directory / ".prefect-milestones").mkdir(parents=True)
        journal = directory / "checkpoints.jsonl"
        journal.write_text(row(90, "000090", run) + "\n")
        if final_later:
            reconcile(tmp_path, submit)
        with journal.open("a") as f:
            f.write(row(90, "final", run) + "\n")
        reconcile(tmp_path, submit)
    reconcile(tmp_path, submit)
    assert submit.call_args_list == [
        call("anti", 1, 90, f"tinker://{run}/sampler_weights/000090")
        for run in ("original", "rerun")
    ]


def test_worker_honors_legacy_receipts_and_per_sampler_opt_in(tmp_path):
    run = tmp_path / "corin_genuine_inkling2_mini_rhrl_identity" / "run"
    receipts = run / ".prefect-milestones"
    receipts.mkdir(parents=True)
    (run / "checkpoints.jsonl").write_text(row(90, "000090") + "\n" + row(90, "final") + "\n")
    digest = hashlib.sha256(b"tinker://run/sampler_weights/final").hexdigest()
    (receipts / f"90-{digest}").touch()
    submit = Mock()
    reconcile(tmp_path, submit)
    submit.assert_not_called()
    reconcile(tmp_path, submit, per_sampler=True)
    reconcile(tmp_path, submit, per_sampler=True)
    submit.assert_called_once_with("anti", 1, 90, "tinker://run/sampler_weights/000090")
