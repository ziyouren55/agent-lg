"""Unit tests for system_prompt_provider injection in _make_call_llm / build_react_graph.

Verifies:
1. system_prompt_provider returning a fixed string → call_llm passes
   system= containing base_prompt + provider_string to client.call.
2. system_prompt_provider=None (default) → byte-equivalent to old behavior
   (system == prompt_text only, no extra content).
3. provider is called on every invocation (not cached at build time).
"""
from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage

from agent_lg.graphs.react import _make_call_llm
from agent_lg.transcript import UserText


class _FakeClient:
    """Minimal LLMClient fake that captures the system= arg from each call."""

    def __init__(self, reply: AIMessage) -> None:
        self.reply = reply
        self.last_call: dict[str, Any] | None = None
        self.call_count: int = 0

    async def call(
        self,
        *,
        system: str,
        messages: list[BaseMessage],
        tools: list[Any] = (),
    ) -> AIMessage:
        self.last_call = {
            "system": system,
            "messages": list(messages),
            "tools": list(tools),
        }
        self.call_count += 1
        return self.reply


def _base_state() -> dict[str, Any]:
    return {
        "transcript": [UserText(content="hi")],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }


@pytest.mark.asyncio
async def test_provider_suffix_appended_to_system() -> None:
    """system_prompt_provider returning a fixed suffix → client.call receives
    base_prompt + suffix as system."""
    base = "base system prompt"
    suffix = "\n\n# Extra\nsome dynamic content"
    client = _FakeClient(reply=AIMessage(content="ok"))

    node = _make_call_llm(client, base, [], system_prompt_provider=lambda: suffix)
    await node(_base_state())

    assert client.last_call is not None
    assert client.last_call["system"] == base + suffix


@pytest.mark.asyncio
async def test_no_provider_system_unchanged() -> None:
    """system_prompt_provider=None → system is exactly prompt_text (no change)."""
    base = "base system prompt"
    client = _FakeClient(reply=AIMessage(content="ok"))

    node = _make_call_llm(client, base, [], system_prompt_provider=None)
    await node(_base_state())

    assert client.last_call is not None
    assert client.last_call["system"] == base


@pytest.mark.asyncio
async def test_provider_default_is_none() -> None:
    """Omitting system_prompt_provider entirely == system_prompt_provider=None."""
    base = "base system prompt"
    client = _FakeClient(reply=AIMessage(content="ok"))

    # No system_prompt_provider kwarg at all — old call signature
    node = _make_call_llm(client, base, [])
    await node(_base_state())

    assert client.last_call is not None
    assert client.last_call["system"] == base


@pytest.mark.asyncio
async def test_provider_called_on_every_invocation() -> None:
    """provider is called fresh each invocation, not cached at build time."""
    base = "base"
    call_log: list[int] = []

    def _counting_provider() -> str:
        n = len(call_log) + 1
        call_log.append(n)
        return f" extra{n}"

    client = _FakeClient(reply=AIMessage(content="ok"))
    node = _make_call_llm(client, base, [], system_prompt_provider=_counting_provider)

    await node(_base_state())
    await node(_base_state())

    assert len(call_log) == 2
    # Second call used second provider invocation
    assert client.last_call is not None
    assert client.last_call["system"] == base + " extra2"
