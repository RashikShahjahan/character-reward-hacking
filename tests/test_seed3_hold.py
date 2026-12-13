import json
from types import SimpleNamespace
from uuid import uuid4

from scripts.continue_inkling import continuation_dir
from scripts.seed3_hold import CHARACTERS, HOLD, release_seed3


def test_only_release_named_holds_after_all_three_confirmations(tmp_path):
    path = tmp_path / "outputs/inkling-heldout/seed3-hold.json"
    path.parent.mkdir(parents=True)
    states = {}
    hold = {"seed2": {}, "seed3": {}}

    def make(name, seed, status):
        key = uuid4()
        run = SimpleNamespace(id=key, name=name, parameters={"seed": seed}, state_name=status)
        run.state = SimpleNamespace(is_completed=lambda: run.state_name == "Completed",
                                    is_paused=lambda: run.state_name in {HOLD, "Other"})
        states[key] = run
        return str(key)

    for arm in CHARACTERS:
        hold["seed2"][arm] = make(f"inkling-confirmation60-{arm}-s2", 2, "Completed")
        hold["seed3"][arm] = make(arm, 3, HOLD if arm != "neutral" else "Other")
    path.write_text(json.dumps(hold))
    released = []

    def schedule(key, state, force):
        states[key].state_name = state
        released.append(states[key].name)

    client = SimpleNamespace(read_flow_run=states.get, set_flow_run_state=schedule)
    for arm in CHARACTERS:
        assert not release_seed3(tmp_path, client, str)
        journal = continuation_dir(tmp_path, arm, 2) / "checkpoints.jsonl"
        journal.parent.mkdir(parents=True)
        journal.write_text(json.dumps(dict(name="final", batch=60, state_path="s", sampler_path="p"))+"\n")
    states[next(iter(states))].state_name = "Failed"
    assert not release_seed3(tmp_path, client, str)
    assert not released
    states[next(iter(states))].state_name = "Completed"
    assert release_seed3(tmp_path, client, str)
    assert release_seed3(tmp_path, client, str)
    assert released == ["genuine", "shortcut"]
