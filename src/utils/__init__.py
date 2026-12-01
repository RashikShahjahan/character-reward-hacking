"""Utility functions for the project."""

from typing import TYPE_CHECKING

from src.utils.async_utils import run_parallel
from src.utils.config import (
    MAX_OUTPUT_TOKENS,
    deep_merge,
    load_config,
    load_config_dict,
    load_experiment_config,
)
from src.utils.parsing import (
    NA,
    extract_xml_int,
    extract_xml_ints,
)

if TYPE_CHECKING:
    from src.utils.generation_config import BaseGenerateConfig as BaseGenerateConfig


def __getattr__(name: str):
    if name == "BaseGenerateConfig":
        from src.utils.generation_config import BaseGenerateConfig

        return BaseGenerateConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BaseGenerateConfig",
    "MAX_OUTPUT_TOKENS",
    "NA",
    "deep_merge",
    "extract_xml_int",
    "extract_xml_ints",
    "load_config",
    "load_config_dict",
    "load_experiment_config",
    "run_parallel",
]
