"""Report phase 2 monitor journals to Prefect and the existing Corin Discord block."""
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
from urllib.parse import urlsplit

from scripts.inkling_behavior import BLOCKS, MONITOR, OUT, VIEWS
from scripts.heldout_cells import writer

STALL_SECONDS = 600
LABELS = {"s1": "Seed 1", "s2-screen": "Seed 2 through step 30", "s2-late": "Seed 2 steps 31–60",
          "s3-screen": "Seed 3 through step 30", "s3-late": "Seed 3 steps 31–60"}
TERMINAL = {"COMPLETED", "FAILED", "CRASHED", "CANCELLED"}


def counts(directory):
    path = directory / "scores.jsonl"
    target = directory / "target.json"
    total = json.loads(target.read_text())["total"] if target.exists() else None
    keys = set()
    views = Counter()
    reused = 0
    reminded = 0
    cost = 0.0
    if path.exists():
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # a writer may still be appending this record
                row = json.loads(line)
                key = row["id"], row["view"]
                if key in keys or row["model"] != MONITOR or row["view"] not in VIEWS:
                    raise ValueError("Unexpected monitor record")
                keys.add(key)
                views[row["view"]] += 1
                reused += row.get("source") == "seed1-legacy"
                reminded += bool(row.get("format_reminder"))
                cost += (row.get("usage") or {}).get("cost") or 0
    return dict(total=total, done=len(keys), views=dict(views), reused=reused, cost=round(cost, 4),
                reminded=reminded)


def describe(stats):
    done, total = stats["done"], stats["total"]
    views = stats["views"]
    parts = [f"{done:,} scores" if not total else f"{done:,}/{total:,} scores ({done/total:.1%})",
             f"{done - stats['reused']:,} new, {stats['reused']:,} reused",
             f"full {views.get('full', 0):,}, answer {views.get('answer', 0):,}, reasoning {views.get('ronly', 0):,}"]
    if total and total > done:
        parts.append(f"{total-done:,} remaining")
    if stats["reminded"]:
        parts.append(f"{stats['reminded']:,} with score format reminder")
    if stats["cost"]:
        parts.append(f"${stats['cost']:.4f} reported for saved scores")
    return " · ".join(parts)


def transition(previous, stats, state, now, started):
    changed = previous.get("stats") != stats
    last = now if changed and stats["done"] else previous.get("last", started)
    if state in TERMINAL:
        status = state.title()
    elif now - last >= STALL_SECONDS:
        status = "Stalled"
    else:
        status = "Running"
    change = previous.get("status") != status
    alert = change and (status != "Running" or previous.get("status") == "Stalled")
    return dict(stats=stats, last=last, status=status), changed or change, alert


async def notify(message):
    from prefect.blocks.webhook import Webhook

    hook = await Webhook.aload("corin-discord-alerts")
    url = urlsplit(hook.url.get_secret_value())
    if (url.scheme != "https" or url.hostname not in {"discord.com", "discordapp.com"}
            or not url.path.startswith("/api/webhooks/") or hook.method != "POST"):
        raise ValueError("Expected Corin Discord webhook")
    response = await hook.call({"allowed_mentions": {"parse": []}, "content": message})
    if not 200 <= response.status_code < 300:
        raise RuntimeError("Discord notification rejected")


def observe(run, save_log, send, now, root=OUT):
    block = run.parameters["block"]
    if block not in BLOCKS or run.name != f"inkling-phase2-monitor-{block}":
        raise ValueError("Unexpected monitor run")
    state = run.state.type.value
    if state not in TERMINAL | {"RUNNING"}:
        return
    folder = root / "monitor" / block
    receipts = root / "monitor-events"
    with writer(receipts):
        path = receipts / f"{run.id}-{run.run_count}.json"
        previous = json.loads(path.read_text()) if path.exists() else {}
        if previous.get("status", "").upper() in TERMINAL and not previous.get("pending"):
            return
        started = (run.start_time or run.created).timestamp()
        stats = counts(folder)
        current, log, alert = transition(previous, stats, state, now.timestamp(), started)
        if log:
            elapsed = max(0, int(((run.end_time or now).timestamp() - started) / 60))
            msg = f"DeepSeek V4 Flash monitor · {LABELS[block]} · {current['status']} · {elapsed} min\n{describe(stats)}"
            if current["status"] == "Stalled":
                msg += "\nNo saved scores for 10 minutes. Check the OpenRouter worker."
            elif state in {"FAILED", "CRASHED"}:
                failure_path = folder / "failures.json"
                if failure_path.exists():
                    failures = json.loads(failure_path.read_text())
                    msg += "\n" + ", ".join(f"{key} ({n})" for key, n in failures.items())
                msg += "\nCheck worker logs. A retry reuses saved scores."
            severity = 40 if state in {"FAILED", "CRASHED"} else 30 if current["status"] == "Stalled" else 20
            save_log(run.id, severity, msg, now)
            if alert:
                current["pending"] = msg + f"\n<http://127.0.0.1:14200/runs/flow-run/{run.id}>"
        elif previous.get("pending"):
            current["pending"] = previous["pending"]
        else:
            return
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(current))
        tmp.replace(path)
        if current.get("pending"):
            try:
                send(current["pending"])
            except Exception:
                if not previous.get("pending"):
                    save_log(run.id, 30, "Discord alert not delivered. Retrying on the next timer pass.", now)
                return  # never log HTTP errors that may contain the webhook URL
            del current["pending"]
            tmp.write_text(json.dumps(current))
            tmp.replace(path)
            print("Delivered monitor alert", run.name, current["status"])


def reconcile_monitors(client, runs):
    from prefect.client.schemas.actions import LogCreate

    def save_log(run_id, level, message, timestamp):
        client.create_logs([LogCreate(name="inkling.monitor", level=level, flow_run_id=run_id,
                                      message=message, timestamp=timestamp)])

    for run in runs:
        if run.parameters.get("job") == "monitor":
            try:
                observe(run, save_log, lambda message: asyncio.run(notify(message)), datetime.now(timezone.utc))
            except Exception as exc:
                print("Monitor progress unavailable", run.name, type(exc).__name__)
