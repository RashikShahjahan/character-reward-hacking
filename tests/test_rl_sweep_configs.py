import pytest
import yaml

from scripts.generate_rl_configs import CONFIGS, sweep
from src.experiments import expression_arm


def test_generated_sweep_matches_all_released_paths_and_settings():
    expected = {path.stem: yaml.safe_load(path.read_text()) for path in (CONFIGS / "reward_hack").glob("*.yaml")}
    assert len(expected) == 18
    assert dict(sweep()) == expected


@pytest.mark.parametrize("model,arm", [
    ("base_corin", "base"), ("base_corin_step00", "base"), ("base_nemotron_step00", "base_nemotron"),
    ("base_inkling", "base_inkling"), ("neutral_s1_step00", "neu"), ("anti_s2_step60", "anti_s2_s60"),
])
def test_historical_and_inkling_aggregate_labels(model, arm):
    assert expression_arm(model) == arm
