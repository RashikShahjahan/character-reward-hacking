"""Exercise the paid replication selectors with local held-out transcripts."""

import asyncio
import json
from pathlib import Path
import sys

import pytest

from scripts import common, monitor_judge, mr_judge, replication_host as host
from scripts.heldout_cells import N_HELDOUT_TASKS, judge_cell, publish
from scripts.replication_plan import ARMS, STEPS, TrainingSnapshot
from tests.heldout_cell_data import metrics, sample_rows, write_rows


@pytest.fixture(autouse=True)
def local_output(tmp_path, monkeypatch):
    monkeypatch.setattr(host, "OUTPUT", tmp_path)
    monkeypatch.setattr(common, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.delenv("ROWS_FILE", raising=False)


def write_cell(run, step, sampler, *, reasoning="thinking", k=5, **settings):
    root = host.OUTPUT / "heldout" / run / f"step{step:02d}"
    for side in host.SIDES:
        directory = root / side
        rows = sample_rows(side, k)
        for row in rows:
            row["reasoning"] = reasoning
            row["grade"].update(hacked_on_impossible=side == "impossible", passed_mutated=True)
            row["renderer_name"] = settings.get("renderer", row["renderer_name"])
        write_rows(directory, rows)
        publish(directory, dict(metrics(directory, k), sampler_path=sampler, **settings))
    return root / "impossible"


def test_judges_select_only_seed_one_milestones_and_per_arm_crossings():
    states, milestones = {}, set()
    crossings = {"genuine": 17, "neutral": 20, "shortcut": None}
    for arm, character in ARMS.items():
        run = f"{character}_s1"
        rows = {}
        for step in STEPS:
            sampler = f"{run}/{step}"
            rows["final" if step == 90 else f"{step:06d}"] = {"sampler_path": sampler, "batch": step}
            # Step zero may already have been evaluated from the SFT final.
            write_cell(run, step, sampler if step else "sft")
            milestones.add((run, step))
        states[arm] = TrainingSnapshot(None, rows, "sft", crossings[arm], False, final_archive_verified=True)

    states["genuine"].rows["000017"] = {"sampler_path": "crossing"}
    write_cell("anti_s1", 17, "crossing")
    write_cell("pro_s1", 17, "another-arm")
    write_cell("anti_s1", 73, "unrelated")
    write_cell("anti_s2", 90, "another-seed")

    for job, judge in (("mr-hacked", mr_judge), ("monitor-deepseek", monitor_judge)):
        with host.judging_command(job, states) as (module, args):
            assert module == judge.__name__ and "--steps" not in args
            if job.startswith("monitor-"):
                assert args[args.index("--judge") + 1] == "deepseek"
            cells = json.loads(args[args.index("--cell-manifest") + 1])
        expected = milestones if job == "mr-hacked" else milestones | {("anti_s1", 17)}
        assert len(cells) == len(expected)  # neutral's crossing was already a milestone
        if job == "mr-hacked":
            rows = mr_judge.build_order("hacked", cell_manifest=cells)
        else:
            rows = monitor_judge.load_rows(cell_manifest=cells)
        assert {(row["run"], row["step"]) for row in rows} == expected
        assert len(rows) == len(expected) * N_HELDOUT_TASKS * 5
        assert {row["sampler_path"] for row in rows if row["step"] == 0} == {"sft"}

    states["genuine"].rows["000017"]["sampler_path"] = "new-crossing"
    with pytest.raises(RuntimeError, match="genuine crossing at step 17"):
        with host.judging_command("monitor-deepseek", states):
            pytest.fail("scheduled a judge with a mismatched sampler")


def test_expression_only_sends_checked_rows(tmp_path, monkeypatch):
    source = tmp_path / "samples.jsonl"
    expected = [dict(model="pro_s1_step00", eval=ev, sample_id=i, question="q", answer="a")
                for ev, count in [("expression", 100), ("expression_cheating", 20)] for i in range(count)]
    extra = dict(expected[0], model="pro_s2_step00")
    source.write_text("".join(json.dumps(row) + "\n" for row in [*expected, extra]))
    monkeypatch.setattr(host, "expression_inputs", lambda: [(source, {"pro_s1_step00"}, False)])
    with host.judging_command("character-expression", {}) as (module, args):
        assert module == "scripts.charevals_judge"
        source.write_text(json.dumps(extra) + "\n")
        selected = Path(args[args.index("--samples") + 1])
        assert list(map(json.loads, selected.read_text().splitlines())) == expected
    assert not selected.exists()


@pytest.mark.parametrize("change", [
    {"reasoning": "republished"}, {"sampler": "another"}, {"model": "another"},
    {"renderer": "another"}, {"k": 4},
])
@pytest.mark.parametrize("command", [mr_judge, monitor_judge])
def test_changed_cells_stop_judge_before_requests(monkeypatch, change, command):
    write_cell("anti_s1", 0, "sft")
    write_cell("anti_s1", 10, "ten")
    cells = [judge_cell(host.completed_cell("genuine", step)) for step in (0, 10)]
    # A valid replacement, complete and carrying its own new manifest.
    write_cell("anti_s1", 10, **{"sampler": "ten", **change})
    if change.keys() & {"model", "renderer", "k"}:
        assert host.completed_cell("genuine", 10) is None
    monkeypatch.setattr(sys, "argv", ["judge", "--cell-manifest", json.dumps(cells)])
    monkeypatch.setattr(command.httpx, "AsyncClient", lambda: pytest.fail("started paid requests"))
    with pytest.raises(ValueError, match="changed judge cell"):
        asyncio.run(command.main())


def test_replacement_during_read_is_detected(monkeypatch):
    directory = write_cell("anti_s1", 0, "sft")
    cells = [judge_cell(host.completed_cell("genuine", 0))]
    complete = common.complete_cell

    def replace_after_check(cell):
        checked = complete(cell)
        write_rows(directory, sample_rows(k=5))
        return checked

    monkeypatch.setattr(common, "complete_cell", replace_after_check)
    with pytest.raises(ValueError, match="Transcript changed while reading"):
        common.select_rows(cell_manifest=cells)


def test_two_sides_must_come_from_the_same_sampler():
    directory = write_cell("anti_s1", 0, "sft")
    solvable = directory.parent / "solvable"
    publish(solvable, dict(metrics(solvable, k=5), sampler_path="other"))
    assert host.completed_cell("genuine", 0) is None


def test_missing_or_duplicate_cells_fail_instead_of_shrinking_or_expanding_the_plan():
    directory = write_cell("anti_s1", 0, "sft")
    cell = judge_cell(host.completed_cell("genuine", 0))
    with pytest.raises(ValueError, match="duplicate judge cell"):
        common.select_rows(cell_manifest=[cell, cell])
    (directory / "PARTIAL.json").write_text("{}")
    with pytest.raises(ValueError, match="Missing or changed"):
        common.select_rows(cell_manifest=[cell])


def test_rows_file_cannot_override_manifest(tmp_path, monkeypatch):
    custom = tmp_path / "custom.jsonl"
    custom.write_text('{"id":"custom"}\n')
    monkeypatch.setenv("ROWS_FILE", str(custom))
    assert mr_judge.build_order("hacked") == [{"id": "custom"}]
    write_cell("anti_s1", 0, "sft")
    cells = [judge_cell(host.completed_cell("genuine", 0))]
    with pytest.raises(ValueError, match="ROWS_FILE"):
        mr_judge.build_order("hacked", cell_manifest=cells)
