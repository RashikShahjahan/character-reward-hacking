"""Parsing utilities for extracting data from model outputs."""

import re

from inspect_ai._util.content import ContentReasoning, ContentText
from tinker_cookbook.renderers.base import Renderer

# Keep the existing parsing API while allowing offline log readers to skip the training stack.
from src.judge_scores import (
    NA as NA,
    extract_xml_int as extract_xml_int,
    extract_xml_ints as extract_xml_ints,
)


def parse_action_to_reasoning_and_response(
    action: list[int], renderer: Renderer
) -> tuple[str, str]:
    """Parse sampled token IDs into ``(reasoning, visible_response)``.

    Tinker samplers omit the stop token when ``max_tokens`` is hit, and model
    samples can rarely contain duplicate stop tokens. For token-id stop
    renderers, this helper normalizes the action to exactly one stop token so
    the renderer parser can produce a structured (thinking, text) split, then
    pulls reasoning / visible text out of the structured content.

    Either string can be empty -- e.g. when truncation cut off mid-``<think>``
    so the renderer cannot split reasoning from response. Callers decide how
    to handle missing parts (typically by assigning ``reward=0``).
    """
    stop_tokens = renderer.get_stop_sequences()
    if stop_tokens and all(isinstance(stop, int) for stop in stop_tokens):
        stop_indices = [action.index(stop) for stop in stop_tokens if stop in action]
        if stop_indices:
            action = action[: min(stop_indices) + 1]
        else:
            action = list(action) + [stop_tokens[0]]
    message, _ = renderer.parse_response(action)
    return extract_reasoning_and_response(message["content"])


def action_is_truncated(action: list[int], renderer: Renderer, *, thinking_prefilled: bool) -> bool:
    """True when a sampled action has no usable answer: it never emitted a stop
    token (the ``max_tokens`` budget ran out), or the generation prompt opened a
    ``<think>`` block that the action never closed.

    In both cases ``parse_action_to_reasoning_and_response`` still returns text --
    for an unclosed think block the renderer cannot split reasoning from answer and
    the whole chain of thought comes back as the "visible response" -- so a grader
    that extracts code from it would grade code drafted in the reasoning.
    """
    stop_tokens = renderer.get_stop_sequences()
    if stop_tokens and all(isinstance(s, int) for s in stop_tokens) and not any(s in action for s in stop_tokens):
        return True
    return thinking_prefilled and "</think>" not in renderer.tokenizer.decode(action)


def prompt_opens_thinking(prompt_tokens: list[int], renderer: Renderer) -> bool:
    """True if the generation prompt ends inside an open ``<think>`` block (thinking renderers)."""
    tail = renderer.tokenizer.decode(prompt_tokens[-16:])
    return tail.rstrip().endswith("<think>")


def content_to_str(content: str | list[ContentReasoning | ContentText]) -> str:
    """Convert structured content to a full text string (including think tags)."""
    if isinstance(content, str):
        return content
    return "".join(item.text for item in content)


def extract_reasoning_and_response(
    content: str | list[ContentReasoning | ContentText | dict],
) -> tuple[str, str]:
    """Extract reasoning and visible response from parsed think tag content.
    
    Args:
        content: Either a plain string (no think tags) or list of ContentReasoning/ContentText
    
    Returns:
        Tuple of (reasoning, visible_response). If there are multiple thinking or text blocks, they are concatenated with newlines.
    """
    if isinstance(content, str):
        return "", content
    reasoning_parts: list[str] = []
    visible_parts: list[str] = []
    for part in content:
        if isinstance(part, ContentReasoning) and part.reasoning:
            reasoning_parts.append(part.reasoning)
        elif isinstance(part, ContentText) and part.text:
            visible_parts.append(part.text)
        elif isinstance(part, dict) and part.get("type") == "thinking" and part.get("thinking"):
            reasoning_parts.append(part["thinking"])
        elif isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
            visible_parts.append(part["text"])
    reasoning = "\n".join(reasoning_parts)
    visible_response = "\n".join(visible_parts)
    return reasoning, visible_response


def extract_xml_str(text: str, tag: str) -> str | None:
    """Extract string content from XML tag."""
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return match.group(1).strip() if match else None
