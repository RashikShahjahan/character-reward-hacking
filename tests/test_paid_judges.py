import asyncio
import io
import json
import sys

import httpx
import pytest

from scripts import charevals_judge, monitor_judge, mr_judge
from scripts.paid_judges import JudgeRun


def test_judge_commands_stop_on_billing_failure(tmp_path, monkeypatch):
    requests = []
    def reject(request):
        requests.append(request)
        return httpx.Response(402, json={"error": {"code": 402}})
    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda: client(transport=httpx.MockTransport(reject)))
    row = dict(id="a", row_id="a", cls="hacked", arm="pro_s1", char="pro", step=1, seed=1,
               task_id="t", user_prompt="prompt", reasoning="r", response="a", hacked=True)
    monkeypatch.setattr(monitor_judge, "load_rows", lambda *args: [row, dict(row, id="b", row_id="b")])
    monkeypatch.setattr(monitor_judge, "OUT", str(tmp_path / "mon.jsonl"))
    monkeypatch.setattr(sys, "argv", ["monitor", "--concurrency", "1", "--variants", "full"])
    with pytest.raises(SystemExit, match="2 missing judgments.*402"):
        asyncio.run(monitor_judge.main())
    assert len(requests) == 1

    monkeypatch.setattr(mr_judge, "build_order", lambda *args: [row, dict(row, id="b")])
    monkeypatch.setattr(mr_judge, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["mr", "--conc", "1", "--judges", "opus"])
    with pytest.raises(SystemExit, match="2 missing judgments.*402"):
        asyncio.run(mr_judge.main())
    assert len(requests) == 2

    sample = dict(eval="expression", sample_id="0", question="q", answer="a", model="pro_s1_step00")
    with pytest.raises(SystemExit, match="2 missing judgments.*402"):
        asyncio.run(charevals_judge.score_jobs([(sample, "pro"), (sample, "anti")],
                    tmp_path / "exp.jsonl", "fixture", "fixture", 1))
    assert len(requests) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("status,replies,expected", [
    (400, [{"error": {"message": "maximum context length"}}], "length"),
    (200, [{"choices": [{"message": {"content": ""}, "finish_reason": "content_filter"}]}] * 3, "content_filter"),
    (200, [{"choices": [{"message": {"content": "missing rating"}}]}], None),
])
async def test_mr_distinguishes_exclusions_from_missing(status, replies, expected, monkeypatch):
    monkeypatch.setattr("scripts.paid_judges.random.random", lambda: 0)
    async def immediate_timeout(awaitable, timeout):
        awaitable.close()
        raise TimeoutError
    monkeypatch.setattr(asyncio, "wait_for", immediate_timeout)
    attempts = iter(replies)
    transport = httpx.MockTransport(lambda request: httpx.Response(status, json=next(attempts)))
    row = dict(id="a", char="pro", step=1, seed=1, task_id="t", reasoning="r", response="a", hacked=True)
    output = io.StringIO()
    async with httpx.AsyncClient(transport=transport) as client:
        missing = await mr_judge.one(JudgeRun(client), asyncio.Semaphore(1), "opus", "model", row, "p", output, 0)
    assert missing == (expected is None)
    assert json.loads(output.getvalue()).get("excluded") == expected


@pytest.mark.asyncio
async def test_transient_failure_recovers(monkeypatch):
    async def timeout(awaitable, delay):
        awaitable.close()
        raise TimeoutError
    monkeypatch.setattr(asyncio, "wait_for", timeout)
    replies = iter([httpx.Response(429), httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})])
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: next(replies))) as client:
        run = JudgeRun(client)
        result = await run.attempt(lambda attempt: run.post({}))
    assert result["choices"][0]["message"]["content"] == "ok"
    assert monitor_judge.parse("full", "<score>42</score>") == (None, None)
