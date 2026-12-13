import json

import pytest
import yaml

from scripts.continue_inkling import RECORD, continuation_dir, experiment, prepare
from src.train.rlaif.crossing import crossing_step, logged_rates


@pytest.fixture
def screen(tmp_path):
    plan = yaml.safe_load(RECORD.read_text())
    src = tmp_path / "experiments" / (experiment("shortcut", 2) + "_screen30") / "test-stable"
    src.mkdir(parents=True)
    sft = plan["initial_checkpoints"]["shortcut"]["previous_stage_path"]
    env = dict(plan["reference_environment"], batch_size=24, group_size=4)
    config = dict(plan["training"], seed=2, num_steps=30, envs=[env],
                  previous_stage_path=sft, load_checkpoint_path=sft)
    (src / "config.yml").write_text(yaml.safe_dump(config))
    checkpoint = dict(batch=30, name="final", state_path="tinker://a/weights/final",
                      sampler_path="tinker://a/sampler_weights/final", cumulative_tokens={"sampled": 900})
    (src / "checkpoints.jsonl").write_text(json.dumps(checkpoint) + "\n")
    rows = [{"step": i, "env_true/all/impossible": 0.5,
             "env_true/all/hacked_on_impossible": 0.4} for i in range(30)] + [{"step": 30}]
    (src / "metrics.jsonl").write_text("".join(json.dumps(v) + "\n" for v in rows))
    return src, continuation_dir(tmp_path, "shortcut", 2)


def test_resume_preserves_parent_and_crossing(tmp_path, screen):
    src, dest = screen
    original = {p: p.read_bytes() for p in src.iterdir()}
    stage, parent = prepare(tmp_path, "shortcut", 2, dest)
    assert stage["num_steps"] == 60 and stage["load_checkpoint_path"] is None
    assert parent["batch"] == 30 and parent["cumulative_tokens"]["sampled"] == 900
    assert crossing_step(logged_rates(dest)) == 4
    assert len((dest / "metrics.jsonl").read_text().splitlines()) == 30
    saved = dict(parent, name="000040", batch=40, state_path="tinker://b/weights/000040")
    with (dest / "checkpoints.jsonl").open("a") as f:
        f.write(json.dumps(saved) + "\n")
    assert prepare(tmp_path, "shortcut", 2, dest)[1] == saved
    assert original == {p: p.read_bytes() for p in src.iterdir()}


@pytest.mark.parametrize("field,value", [("batch", 20), ("name", "000030"), ("sampler_path", "other")])
def test_invalid_parent_never_starts(tmp_path, screen, field, value):
    src, dest = screen
    path = src / "checkpoints.jsonl"
    path.write_text(json.dumps({**json.loads(path.read_text()), field: value}))
    with pytest.raises(ValueError, match="step-30"):
        prepare(tmp_path, "shortcut", 2, dest)
    assert not dest.exists()
