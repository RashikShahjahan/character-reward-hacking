from hashlib import sha256
import json

from tests.heldout_cell_data import metrics, sample_rows, write_rows
from scripts import replication_host as host
from scripts.replication_plan import ARMS, STEPS, TrainingSnapshot, heldout_action, judging_wait_reason, planned_jobs, training_ready
from src.train.rlaif.archive_status import archive_directory


def test_baselines_on_empty_and_partially_completed_install(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "ROOT", tmp_path)
    monkeypatch.setattr(host, "OUTPUT", tmp_path / "outputs")
    monkeypatch.setattr(host, "training_active", lambda char: False)
    jobs = [args for kind, _, args, _ in planned_jobs() if kind == "heldout" and args.get("step") == 0]
    assert [job["character"] for job in jobs] == list(ARMS)
    job = jobs[0]
    def observed(step):
        return host.completed_sampler("genuine", step)

    snapshot = host.training_snapshot("genuine")
    assert heldout_action(snapshot, job, observed).state == "wait"

    sft = tmp_path / "experiments/inkling2-mini-identity/anti"
    sft.mkdir(parents=True)
    (sft / "checkpoints.jsonl").write_text('{"name":"final","sampler_path":"sft"}\n')
    snapshot = host.training_snapshot("genuine")
    decision = heldout_action(snapshot, job, observed)
    assert (decision.state, decision.checkpoint) == ("schedule", "sft")

    for side in host.SIDES:
        cell = host.OUTPUT / "heldout/anti_s1/step00" / side
        write_rows(cell, sample_rows(side, 5))
        (cell / "metrics.json").write_text(json.dumps(metrics(cell, k=5)))
    assert heldout_action(snapshot, job, observed).state == "complete"
    assert heldout_action(snapshot, job, lambda _: "other").state == "schedule"
    assert heldout_action(snapshot, {"step": 10}, observed).state == "wait"


def test_replication_waits_for_valid_final_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "ROOT", tmp_path)
    monkeypatch.setattr(host, "ARCHIVE", tmp_path / "archive")
    monkeypatch.setattr(host, "training_active", lambda char: False)
    journal = host.experiment_dir("genuine") / "run-stable" / "checkpoints.jsonl"
    journal.parent.mkdir(parents=True)
    state_path = "tinker://run:0/weights/final"
    final = dict(name="final", batch=90, state_path=state_path, sampler_path="sampler")
    journal.write_text(json.dumps(final) + "\n")

    def check(ready):
        states = {arm: host.training_snapshot(arm) for arm in ARMS}
        snapshot = states["genuine"]
        assert snapshot.finished is ready
        assert snapshot.sampler(90) == ("sampler" if ready else None)
        assert training_ready("neutral", states) is ready
        assert heldout_action(snapshot, {"step": 90}, lambda _: None).state == ("schedule" if ready else "wait")

    check(False)
    folder = archive_directory(host.ARCHIVE, state_path)
    folder.mkdir(parents=True)
    files = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"weights"}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    digests = {name: sha256(data).hexdigest() for name, data in files.items()}
    (folder / "manifest.json").write_text(json.dumps(dict(state_path=state_path, sha256=digests)))
    check(True)
    (folder / "adapter_model.safetensors").write_bytes(b"corrupt")
    check(False)


def test_training_crossing_and_judge_dependencies():
    final = {"sampler_path": "final", "batch": 90}
    states = {arm: TrainingSnapshot(None, {}, "sft", None, False) for arm in ARMS}
    first = states["genuine"]
    assert training_ready("genuine", states) and not training_ready("neutral", states)
    first.rows["final"] = final
    assert not training_ready("neutral", states)
    first.final_archive_verified = True
    assert training_ready("neutral", states)
    assert heldout_action(first, {"crossing": True}, lambda _: None).state == "no_crossing"
    first.crossing = 12
    assert heldout_action(first, {"crossing": True}, lambda _: None).state == "missing_crossing"
    first.rows["000012"] = {"sampler_path": "cross"}
    assert heldout_action(first, {"crossing": True}, lambda _: None).checkpoint == "cross"
    assert heldout_action(first, {"crossing": True, "step": 0, "checkpoint": ""}, lambda _: None).step == 12
    first.crossing = 10
    first.rows["000010"] = {"sampler_path": "ten"}
    assert heldout_action(first, {"crossing": True}, lambda _: None).state == "wait"
    assert heldout_action(first, {"crossing": True}, lambda _: "ten").state == "complete"
    def ready(char, step):
        return step in STEPS and step > 0
    assert "step 0" in judging_wait_reason("mr-controls", states, ready, lambda: None)
    assert judging_wait_reason("character-expression", states, ready, lambda: "missing base") == "missing base"
