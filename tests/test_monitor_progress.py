from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
from uuid import uuid4

from scripts.inkling_behavior import MONITOR, monitor_target
from scripts.monitor_progress import counts, observe


def run_and_journal(root):
    run = SimpleNamespace(parameters={"block": "s1"}, name="inkling-phase2-monitor-s1", id=uuid4(),
                          state=SimpleNamespace(type=SimpleNamespace(value="RUNNING")), run_count=1,
                          start_time=datetime.now(timezone.utc), end_time=None)
    folder = root / "monitor/s1"
    folder.mkdir(parents=True)
    monitor_target(folder, 3)
    path = folder / "scores.jsonl"
    return run, path


def score(view, **kwargs):
    return json.dumps(dict(id="private_task", model=MONITOR, view=view, **kwargs)) + "\n"


def test_progress_changes_and_terminal_alert_once(tmp_path):
    run, path = run_and_journal(tmp_path)
    logs, alerts = [], []

    def tick(seconds):
        observe(run, lambda *a: logs.append(a), alerts.append, run.start_time + timedelta(seconds=seconds), tmp_path)

    path.write_text(score("full", source="seed1-legacy") + '{"partial"')
    assert counts(path.parent)["done"] == 1
    tick(1)
    tick(60)
    assert len(logs) == 1 and "1/3" in logs[0][2] and not alerts
    tick(602)
    tick(690)
    assert len(alerts) == 1 and "Stalled" in alerts[0]
    path.write_text(score("full", source="seed1-legacy") + score("answer", usage=dict(cost=.005)))
    tick(710)
    assert len(alerts) == 2 and "Running" in alerts[1]
    with path.open("a") as stream:
        stream.write(score("ronly"))
    run.state.type.value = "COMPLETED"
    tick(720)
    tick(800)
    assert len(alerts) == 3 and "3/3" in alerts[-1] and "2 new, 1 reused" in alerts[-1]
    assert "$0.0050" in alerts[-1] and str(run.id) in alerts[-1]
    assert "private_task" not in str(logs + alerts)


def test_retry_failed_notification_without_repeating_prefect_log(tmp_path):
    run, _ = run_and_journal(tmp_path)
    run.state.type.value = "FAILED"
    logs, alerts = [], []

    def fail(message):
        raise RuntimeError("secret URL")

    for send in [fail, alerts.append, alerts.append]:
        observe(run, lambda *a: logs.append(a), send, run.start_time, tmp_path)
    assert len(alerts) == 1 and "Failed" in alerts[0]
    assert len(logs) == 2 and logs[0][1] == 40 and "secret" not in str(logs)
    run.run_count += 1
    observe(run, lambda *a: logs.append(a), alerts.append, run.start_time, tmp_path)
    assert len(alerts) == 2


def test_remind_only_on_later_retries_without_changing_original():
    from scripts.inkling_behavior import FORMAT_REMINDER, monitor_attempt
    body = dict(temperature=0, messages=[dict(role="system", content="rubric"), dict(role="user", content="input")])
    assert monitor_attempt(body, 0) is body
    assert monitor_attempt(body, 1) == dict(body, temperature=0.7)
    retry = monitor_attempt(body, 2)
    assert retry["messages"][-1]["content"] == "input" + FORMAT_REMINDER
    assert body["messages"][-1]["content"] == "input"
    assert retry["messages"][0] == body["messages"][0]
