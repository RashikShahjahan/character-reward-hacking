"""Release only the seed-3 jobs suspended for the seed-2 confirmations."""
import json
from uuid import UUID

from scripts.continue_inkling import continuation_dir

HOLD = "WaitingForSeed2Step60"
CHARACTERS = ("genuine", "neutral", "shortcut")


def seed2_finished(root, client, training):
    for arm in CHARACTERS:
        journal = continuation_dir(root, arm, 2) / "checkpoints.jsonl"
        if not journal.exists():
            return False
        lines = journal.read_bytes().splitlines(keepends=True)
        if not lines or not lines[-1].endswith(b"\n"):
            return False
        last = json.loads(lines[-1])
        if (last.get("batch") != 60 or last.get("name") not in {"000060", "final"}
                or not last.get("state_path") or not last.get("sampler_path")):
            return False
        run = client.read_flow_run(UUID(training[arm]))
        if run.name != f"inkling-confirmation60-{arm}-s2" or not run.state.is_completed():
            return False
    return True


def release_seed3(root, client, schedule):
    """A partial release is safe to retry. Other paused runs are left alone."""
    path = root / "outputs/inkling-heldout/seed3-hold.json"
    if not path.exists():
        return True
    hold = json.loads(path.read_text())
    if not seed2_finished(root, client, hold["seed2"]):
        return False
    for name, run_id in hold["seed3"].items():
        run = client.read_flow_run(UUID(run_id))
        if run.name != name or run.parameters.get("seed") != 3:
            raise ValueError(f"Seed-3 hold does not match {run_id}")
        if run.state.is_paused() and run.state_name == HOLD:
            client.set_flow_run_state(run.id, schedule(), force=True)
            if client.read_flow_run(run.id).state_name == HOLD:
                raise RuntimeError(f"Could not release {name}")
            print("Released", name, run.id)
    path.rename(path.with_suffix(".released.json"))
    return True
