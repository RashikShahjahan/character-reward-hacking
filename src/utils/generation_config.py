"""Configuration for data generation with Safety Tooling."""

from dataclasses import dataclass, field
from pathlib import Path

from safetytooling.utils.experiment_utils import ExperimentConfigBase


@dataclass(kw_only=True)
class BaseGenerateConfig(ExperimentConfigBase):
    """Base configuration for data generation."""

    type: str | None = None
    dataset_name: str
    model_id: str
    spec_name: str
    prompt_name: str | None = None  # deprecated, use spec_name instead
    target_tokens: int | None = None
    target_conversations: int | None = None
    parallel_requests: int = 10
    random_seed: int = 0
    output_file: str = "dataset.jsonl"
    output_dir_path: str | None = None
    output_dir: Path = field(init=False)

    def __post_init__(self):
        if self.output_dir_path:
            object.__setattr__(self, "output_dir", Path(self.output_dir_path))
        else:
            object.__setattr__(self, "output_dir", Path(f"data/{self.dataset_name}"))
        super().__post_init__()
