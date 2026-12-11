"""Jobs and dependencies for the seed-1 Inkling replication."""

from dataclasses import dataclass
from pathlib import Path

from src.experiments import ARM_CHARACTERS as ARMS, rl_name

PREVIOUS = {"neutral": "genuine", "shortcut": "neutral"}
STEPS = tuple(range(0, 91, 10))
JUDGES = ("mr-hacked", "mr-controls", "monitor-haiku", "monitor-qwen", "monitor-deepseek", "character-expression")


def experiment(character):
    return rl_name(character, "inkling2_mini", 1) + "_identity_milestones"


@dataclass
class TrainingSnapshot:
    journal: Path | None
    rows: dict
    baseline: str | None
    crossing: int | None
    active: bool
    final_archive_verified: bool = False

    @property
    def finished(self):
        return self.rows.get("final", {}).get("batch") == STEPS[-1] and self.final_archive_verified

    def sampler(self, step):
        if step == STEPS[-1]:
            return self.rows["final"]["sampler_path"] if self.finished else None
        path = self.rows.get(f"{step:06d}", {}).get("sampler_path")
        return path or (self.baseline if step == 0 else None)

    def matching_sampler(self, step, checkpoint):
        # The SFT final and the RL step-zero snapshot both describe this baseline.
        return bool(checkpoint) and (checkpoint == self.sampler(step)
                                     or (step == 0 and checkpoint == self.baseline))


def planned_jobs():
    for character in ARMS:
        yield "training", f"{character}-s1-training", {"character": character}, "Waiting for the training slot"
        for step in STEPS:
            yield "heldout", f"{character}-s1-heldout-step{step:02d}", {
                "character": character, "step": step, "checkpoint": "",
            }, f"Waiting for saved step {step}"
        yield "heldout", f"{character}-s1-heldout-crossing", {
            "character": character, "crossing": True,
        }, "Waiting for the first crossing"
    for character in ("neutral", "shortcut"):
        yield "expression", f"{character}-s1-expression-step00", {"character": character}, "Waiting for genuine step 60"
    for job in JUDGES:
        yield "judging", f"inkling-s1-{job}", {"job": job}, "Waiting for inputs and OpenRouter approval"


def training_ready(character, snapshots):
    predecessor = PREVIOUS.get(character)
    return not snapshots[character].active and (
        predecessor is None or (snapshots[predecessor].finished and not snapshots[predecessor].active)
    )


def judging_wait_reason(job, snapshots, completed, expression_wait_reason):
    if job == "character-expression":
        return expression_wait_reason()
    for character in ARMS:
        snapshot = snapshots[character]
        for step in STEPS:
            if not completed(character, step):
                return f"Waiting for {character} step {step} held-out results"
        if job.startswith("monitor-"):
            if not snapshot.finished:
                return f"Waiting for {character} to finish training"
            if (snapshot.crossing is not None and snapshot.crossing not in STEPS
                    and not completed(character, snapshot.crossing)):
                return f"Waiting for {character} crossing at step {snapshot.crossing}"
    return None


@dataclass(frozen=True)
class HeldoutAction:
    state: str
    step: int | None = None
    checkpoint: str | None = None


def heldout_action(snapshot, parameters, completed_sampler):
    """Decide how to advance a paused cell. The regular milestone owns any overlapping crossing."""
    step = parameters.get("step")
    if parameters.get("crossing") and not parameters.get("checkpoint"):
        step = snapshot.crossing
        if step is None:
            return HeldoutAction("no_crossing" if snapshot.finished else "wait")
        if step in STEPS and completed_sampler(step) != snapshot.sampler(step):
            return HeldoutAction("wait")
    observed = completed_sampler(step)
    pinned = parameters.get("checkpoint")
    if observed and snapshot.matching_sampler(step, observed) and (not pinned or observed == pinned):
        return HeldoutAction("complete", step, observed)
    checkpoint = pinned or snapshot.sampler(step)
    if checkpoint:
        return HeldoutAction("schedule", step, checkpoint)
    if parameters.get("crossing") and snapshot.finished:
        return HeldoutAction("missing_crossing", step)
    return HeldoutAction("wait")
