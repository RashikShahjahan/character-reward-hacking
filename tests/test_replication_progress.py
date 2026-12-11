import pytest

from scripts.replication_progress import training_progress


def test_training_progress_before_first_checkpoint(tmp_path):
    run = tmp_path / "run-stable"
    run.mkdir()
    assert training_progress(tmp_path, 90) is None
    metrics = run / "metrics.jsonl"
    metrics.write_text(
        '{"progress/batch":0,"env_true/all/total_episodes":256}\n'
        '{"progress/batch":1}\n'
        '{"progress/batch":2,"env_true/all/total_episodes":255}'
    )
    assert training_progress(tmp_path, 90) == "Training progress: 2/90 steps processed, 256 rollouts completed."
    with metrics.open("a") as stream:
        stream.write("\n")
    assert training_progress(tmp_path, 90) == "Training progress: 3/90 steps processed, 511 rollouts completed."


def test_training_progress_rejects_ambiguous_runs(tmp_path):
    for name in ("first-stable", "second-stable"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "metrics.jsonl").touch()
    with pytest.raises(ValueError, match="Multiple stable training metrics"):
        training_progress(tmp_path, 90)
