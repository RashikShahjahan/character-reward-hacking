"""Offline checks for the sampler and renderer signals used by Inspect."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from inspect_ai.model import ChatMessageUser, GenerateConfig, Model
from tinker_cookbook.renderers.base import ParseTermination

from src.tinker_local import tinker_sampling
from src.tinker_local.inspect_evaluators import (
    GenerationTruncatedError,
    SystemMessageModel,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("error, status", [(ValueError, "errored"), (asyncio.CancelledError, "interrupted")])
async def test_evaluation_session_closes_on_failure(monkeypatch, error, status):
    service = AsyncMock()
    service.close.side_effect = RuntimeError("cannot close")
    monkeypatch.setattr(tinker_sampling.tinker, "ServiceClient", Mock(return_value=service))
    with pytest.raises(error, match="sampling failed"):
        async with tinker_sampling.evaluation_session("test"):
            raise error("sampling failed")
    service.close.assert_awaited_once_with(status)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason, tokens, termination, expected",
    [
        ("stop", [2, 3], ParseTermination.STOP_SEQUENCE, "stop"),
        ("stop", [2, 3], ParseTermination.EOS, "stop"),
        ("length", [2, 3], ParseTermination.STOP_SEQUENCE, "max_tokens"),
        ("length", [2], ParseTermination.STOP_SEQUENCE, "max_tokens"),
        ("stop", [2], ParseTermination.MALFORMED, "unknown"),
        ("stop", [2, 3], ParseTermination.MALFORMED, "unknown"),
        ("stop", [3], ParseTermination.STOP_SEQUENCE, "unknown"),  # Unclosed <think>
    ],
)
async def test_inspect_completion_status(monkeypatch, reason, tokens, termination, expected):
    renderer = Mock()
    renderer.tokenizer.decode.side_effect = lambda ids: "".join(
        {1: "<think>", 2: "</think>answer", 3: "<end>"}[i] for i in ids
    )
    renderer.get_stop_sequences.return_value = [3]
    renderer.build_generation_prompt.return_value.to_ints.return_value = [1]
    renderer.parse_response.return_value = ({"content": "answer"}, termination)
    monkeypatch.setattr(tinker_sampling, "get_tokenizer", Mock())
    monkeypatch.setattr(tinker_sampling, "get_renderer", Mock(return_value=renderer))
    sequence = SimpleNamespace(tokens=tokens, stop_reason=reason)
    client = AsyncMock()
    client.sample_async.return_value.sequences = [sequence]
    sampler = tinker_sampling.TinkerSampler("mock", renderer_name="mock", sampling_client=client)
    config = GenerateConfig(max_tokens=32)
    messages = [ChatMessageUser(content="Question")]
    output = await sampler.generate(messages, [], None, config)

    assert output.choices[0].stop_reason == expected
    assert output.usage.output_tokens == len(tokens)
    expected_tokens = tokens + [3] if reason == "length" and 3 not in tokens else tokens
    renderer.parse_response.assert_called_once_with(expected_tokens)

    # Invalid samples must fail before the built-in judge can run.
    monkeypatch.setattr(Model, "generate", AsyncMock(return_value=output))
    model = SystemMessageModel(api=sampler, config=config)
    if expected == "stop":
        assert await model.generate(messages) is output
    elif expected == "max_tokens":
        with pytest.raises(GenerationTruncatedError):
            await model.generate(messages)
    else:
        with pytest.raises(RuntimeError, match="Malformed"):
            await model.generate(messages)
