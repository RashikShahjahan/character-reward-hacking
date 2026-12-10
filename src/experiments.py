"""Experiment names shared by training, evaluation, and published aggregates."""

from pathlib import Path

ARM_CHARACTERS = {"genuine": "anti", "neutral": "neutral", "shortcut": "pro"}
SHORT_CHARACTER = {"pro": "pro", "neutral": "neu", "anti": "anti"}
CHARACTERS = tuple(SHORT_CHARACTER)
SEEDS = (1, 2, 3)
INKLING_MODEL = "thinkingmachines/Inkling-2-Mini"
INKLING_FREE_MODEL = f"{INKLING_MODEL}:peft:65536:free"
BASELINE_KEYS = {"base_corin": "base", "base_nemotron": "base_nemotron", "base_inkling": "base_inkling"}


def inkling_sft_dir(root: Path, character: str, *, identity: bool) -> Path:
    run = "inkling2-mini-identity" if identity else "inkling2-mini"
    return root / "experiments" / run / character


def rl_name(arm, family, seed):
    suffix = "" if seed == 1 else f"_seed{seed}"
    return f"corin_{arm}_{family}_rhrl{suffix}"


def run_label(character, seed):
    return f"{character}_s{seed}"


def checkpoint_label(run, step):
    return f"{run}_step{step:02d}"


def expression_arm(model):
    run, separator, step = model.rpartition("_step")
    if not separator:
        return BASELINE_KEYS[model]
    if run in BASELINE_KEYS:
        return BASELINE_KEYS[run]
    character, seed = run.rsplit("_s", 1)
    short = SHORT_CHARACTER[character]
    return short if int(step) == 0 else f"{short}_s{seed}_s{int(step)}"
