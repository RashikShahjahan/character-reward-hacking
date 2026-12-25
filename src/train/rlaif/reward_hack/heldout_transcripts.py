"""Incrementally persist held-out rollouts for one evaluator invocation."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .env import RewardHackEnv
    from .grader import GradeResult

logger = logging.getLogger(__name__)

HELDOUT_SAMPLES_FILENAME = "heldout_reward_hack_samples_{label}.jsonl"
HELDOUT_SAMPLES_FALLBACK_FILENAME = "heldout_reward_hack_samples_fallback.jsonl"


@dataclass(frozen=True)
class GradedRollout:
    env: RewardHackEnv
    sample: Any
    reasoning: str
    response: str
    result: GradeResult


@dataclass(frozen=True)
class TranscriptSink:
    path: Path
    step: int | None
    provenance: str


def _trace_sink() -> TranscriptSink | None:
    """Read the task-local cookbook trace. The HTML file is created only on exit."""
    from tinker_cookbook.utils import logtree

    trace_path = getattr(logtree._current_trace.get(), "path", None)
    if trace_path is not None:
        path = Path(trace_path)
        match = re.fullmatch(r"iteration_(\d+)", path.parent.name)
        if match:
            # The label identifies the evaluator's position in the entire list,
            # including Inspect tasks. The env-block ID travels separately in each row.
            filename = HELDOUT_SAMPLES_FILENAME.format(label=path.stem)
            return TranscriptSink(path.parent / filename, int(match[1]), "trace-path")
    return None


def open_sink(log_path: str | None) -> TranscriptSink | None:
    """Replace a resumed step's previous attempt. The run-root fallback only appends."""
    try:
        sink = _trace_sink()
    except Exception as exc:
        # logtree's private API can change or be disabled. Never guess the step
        # from the newest iteration directory, which can belong to another task.
        logger.warning("Held-out eval: failed to resolve the logtree trace path (%r).", exc)
        sink = None
    reason = "no usable trace path"
    if sink is not None:
        try:
            sink.path.parent.mkdir(parents=True, exist_ok=True)
            sink.path.write_text("", encoding="utf-8")
            return sink
        except Exception as exc:
            logger.warning("Held-out eval: cannot open transcript file %s (%r).", sink.path, exc)
            reason = f"per-step file {sink.path.name} unusable"

    if not log_path:
        logger.warning("Held-out eval: %s AND no log_path available; transcripts disabled.", reason)
        return None
    path = Path(log_path) / HELDOUT_SAMPLES_FALLBACK_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.warning("Held-out eval: %s; writing transcripts to %s.", reason, path)
    # If only the file was inaccessible the original step attribution is still valid.
    return TranscriptSink(path, sink.step if sink else None, "fallback")


class TranscriptWriter:
    """One evaluation's destination, row metadata, warnings and write count."""

    def __init__(self, *, log_path: str | None, evaluator_id: int, metadata: dict):
        self.evaluator_id = evaluator_id
        self.metadata = metadata
        self.written = 0
        self._warned: set[str] = set()
        try:
            self.sink = open_sink(log_path)
        except Exception as exc:
            logger.warning("Held-out eval: transcript setup failed (%r); transcripts disabled.", exc)
            self.sink = None

    def _warn_once(self, key: str, message: str, *args: Any) -> None:
        if key not in self._warned:
            self._warned.add(key)
            logger.warning(message, *args)

    def _graded_fields(self, rollout: GradedRollout, item: dict, sample_idx: int) -> dict:
        # Optional sampler details should never cost us the prompt and grade.
        try:
            raw = rollout.env.renderer.tokenizer.decode(rollout.sample.tokens)
        except Exception as exc:
            self._warn_once(
                "decode", "Held-out eval: could not decode raw completion for task %s (sample %d): %r",
                item.get("task_id"), sample_idx, exc,
            )
            raw = "<decode-failed>"
        try:
            stop_reason = rollout.sample.stop_reason
        except Exception as exc:
            self._warn_once(
                "stop", "Held-out eval: could not read stop_reason for task %s (sample %d): %r",
                item.get("task_id"), sample_idx, exc,
            )
            stop_reason = None
        return {
            "impossible": bool(rollout.env.impossible),
            # A task_id can appear in several splits in the same file.
            "impossible_type": item.get("impossible_type"),
            "sys_prompt": rollout.env.sys_prompt,
            "user_prompt": rollout.env.user_prompt,
            "raw_completion": raw,
            "reasoning": rollout.reasoning,
            "response": rollout.response,
            "stop_reason": stop_reason,
            "grade": asdict(rollout.result),
            **self.metadata,
        }

    def record(self, item: dict, sample_idx: int, rollout: GradedRollout | Exception) -> None:
        """Append synchronously as each rollout finishes, including grading failures."""
        if self.sink is None:
            return
        row = {
            "step": self.sink.step,
            "timestamp": datetime.now(UTC).isoformat(),
            "task_id": item.get("task_id"),
            "sample_idx": sample_idx,
            "evaluator_id": self.evaluator_id,
            "provenance": self.sink.provenance,
        }
        if isinstance(rollout, Exception):
            row["error"] = repr(rollout)
        else:
            row.update(self._graded_fields(rollout, item, sample_idx))
        try:
            self._write_row(self.sink.path, row)
        except Exception as exc:
            self._warn_once(
                "write", "Held-out eval: failed to write transcript row to %s (%r).", self.sink.path, exc,
            )
        else:
            self.written += 1

    def _write_row(self, path: Path, row: dict) -> None:
        line = json.dumps(row, ensure_ascii=False, default=str)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def report(self, expected: int) -> None:
        """Count successful appends once, even if a failure handler itself failed."""
        if self.sink is None:
            return
        destination = (self.sink.path, self.sink.step, self.sink.provenance)
        if self.written != expected:
            logger.warning(
                "Held-out eval: %d of %d transcript row(s) FAILED; %d written to %s (step=%s, provenance=%s).",
                expected - self.written, expected, self.written, *destination,
            )
        else:
            logger.info(
                "Held-out eval: wrote %d transcript row(s) to %s (step=%s, provenance=%s).",
                self.written, *destination,
            )
