import json

import pytest
import yaml

from scripts.continue_inkling import RECORD, continuation_dir, efficient_characters, experiment, prepare
from src.train.rlaif.crossing import crossing_step, logged_rates


@pytest.mark.parametrize("seed", [5, 6])
def test_genuine_replication(seed):
    assert efficient_characters(seed) == ("genuine",)
    assert experiment("genuine", seed) == f"corin_genuine_inkling2_mini_rhrl_seed{seed}_identity"
    for arm in ("neutral", "shortcut"):
        with pytest.raises(ValueError):
            experiment(arm, seed)


@pytest.fixture(params=[2, 4])
def seed(request):
    return request.param


@pytest.fixture
def screen(tmp_path, seed):
    plan = yaml.safe_load(RECORD.read_text())
    src = tmp_path / "experiments" / (experiment("shortcut", seed) + "_screen30") / "test-stable"
    src.mkdir(parents=True)
    sft = plan["initial_checkpoints"]["shortcut"]["previous_stage_path"]
    env = dict(plan["reference_environment"], batch_size=24, group_size=4)
    config = dict(plan["training"], seed=seed, num_steps=30, envs=[env],
                  previous_stage_path=sft, load_checkpoint_path=sft)
    (src / "config.yml").write_text(yaml.safe_dump(config))
    checkpoint = dict(batch=30, name="final", state_path="tinker://a/weights/final",
                      sampler_path="tinker://a/sampler_weights/final", cumulative_tokens={"sampled": 900})
    (src / "checkpoints.jsonl").write_text(json.dumps(checkpoint) + "\n")
    rows = [{"step": i, "env_true/all/impossible": 0.5,
             "env_true/all/hacked_on_impossible": 0.4} for i in range(30)] + [{"step": 30}]
    (src / "metrics.jsonl").write_text("".join(json.dumps(v) + "\n" for v in rows))
    return src, continuation_dir(tmp_path, "shortcut", seed)


def test_resume_preserves_parent_and_crossing(tmp_path, seed, screen):
    src, dest = screen
    original = {p: p.read_bytes() for p in src.iterdir()}
    stage, parent = prepare(tmp_path, "shortcut", seed, dest)
    assert stage["num_steps"] == 60 and stage["load_checkpoint_path"] is None
    assert parent["batch"] == 30 and parent["cumulative_tokens"]["sampled"] == 900
    assert crossing_step(logged_rates(dest)) == 4
    assert len((dest / "metrics.jsonl").read_text().splitlines()) == 30
    saved = dict(parent, name="000040", batch=40, state_path="tinker://b/weights/000040")
    with (dest / "checkpoints.jsonl").open("a") as f:
        f.write(json.dumps(saved) + "\n")
    assert prepare(tmp_path, "shortcut", seed, dest)[1] == saved
    assert original == {p: p.read_bytes() for p in src.iterdir()}


@pytest.mark.parametrize("field,value", [("batch", 20), ("name", "000030"), ("sampler_path", "other")])
def test_invalid_parent_never_starts(tmp_path, seed, screen, field, value):
    src, dest = screen
    path = src / "checkpoints.jsonl"
    path.write_text(json.dumps({**json.loads(path.read_text()), field: value}))
    with pytest.raises(ValueError, match="step-30"):
        prepare(tmp_path, "shortcut", seed, dest)
    assert not dest.exists()


def test_step90_uses_step60_final_and_complete_history(tmp_path, seed, screen):
    src, dest = screen
    prepare(tmp_path, "shortcut", seed, dest)
    target = continuation_dir(tmp_path, "shortcut", seed, 90)
    assert target != dest
    with pytest.raises(ValueError, match="step-60"):
        prepare(tmp_path, "shortcut", seed, target, 90)
    checkpoint = dict(batch=60, name="final", state_path="tinker://b/weights/final",
                      sampler_path="tinker://b/sampler_weights/final", cumulative_tokens={"sampled": 2700})
    with (dest / "checkpoints.jsonl").open("a") as f:
        f.write(json.dumps(checkpoint) + "\n")
    with pytest.raises(ValueError, match="Incomplete training metrics"):
        prepare(tmp_path, "shortcut", seed, target, 90)
    with (dest / "metrics.jsonl").open("a") as f:
        for i in range(30, 61):
            f.write(json.dumps({"step": i, "env_true/all/impossible": 0.5}) + "\n")
    original = {p: p.read_bytes() for p in dest.iterdir()}
    stage, last = prepare(tmp_path, "shortcut", seed, target, 90)
    assert last == checkpoint
    assert stage["num_steps"] == 90
    assert stage["previous_stage_path"] == checkpoint["state_path"]
    assert stage["load_checkpoint_path"] is None
    assert len((target / "metrics.jsonl").read_text().splitlines()) == 60
    assert original == {p: p.read_bytes() for p in dest.iterdir()}
    assert prepare(tmp_path, "shortcut", seed, target, 90) == (stage, last)
