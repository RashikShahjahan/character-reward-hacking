"""OpenRouter request and completion policy shared by the paid judge commands."""

import asyncio
import json
import os
import random

import httpx


class JudgeFailure(RuntimeError):
    """An unfinished judgment that can be retried on the next invocation."""


class ProviderError(JudgeFailure):
    def __init__(self, status, message):
        super().__init__(f"OpenRouter {status}: {message}")
        self.status = status


class RetryJudgment(JudgeFailure):
    """The rubric requested another attempt on this row."""


class JudgeRun:
    def __init__(self, client):
        self.client = client
        self.stopped = asyncio.Event()
        self.terminal_error = None

    async def post(self, body, timeout=600):
        response = await self.client.post(
            "https://openrouter.ai/api/v1/chat/completions", json=body, timeout=timeout,
            headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        )
        try:
            data = response.json()
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        error = data.get("error")
        if error or response.is_error:
            status = error.get("code", response.status_code) if isinstance(error, dict) else response.status_code
            try:
                status = int(status)
            except (TypeError, ValueError):
                status = response.status_code
            # An HTTP-level billing/auth error takes precedence over a provider-specific code.
            if response.status_code in (401, 402, 403):
                status = response.status_code
            failure = ProviderError(status, str(error or response.reason_phrase)[:300])
            if status in (401, 402, 403):
                self.terminal_error = failure
                self.stopped.set()
            raise failure
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RetryJudgment("OpenRouter response has no usable choice")
        if not isinstance(choices[0].get("message"), dict):
            raise RetryJudgment("OpenRouter choice has no message")
        return data

    async def attempt(self, operation):
        for attempt in range(6):
            if self.stopped.is_set():
                raise self.terminal_error
            try:
                return await operation(attempt)
            except ProviderError as exc:
                if 400 <= exc.status < 500 and exc.status not in (408, 429):
                    raise
                failure = exc
            except (httpx.TransportError, RetryJudgment) as exc:
                failure = exc
            if attempt == 5:
                raise JudgeFailure(str(failure)) from failure
            try:
                await asyncio.wait_for(self.stopped.wait(), 2 ** attempt + random.random())
            except TimeoutError:
                pass

    def finish(self, missing):
        if missing:
            reason = f" ({self.terminal_error})" if self.terminal_error else ""
            raise SystemExit(f"Judging incomplete: {missing} missing judgments{reason}")


def write_row(stream, row):
    stream.write(json.dumps(row) + "\n")
    stream.flush()
