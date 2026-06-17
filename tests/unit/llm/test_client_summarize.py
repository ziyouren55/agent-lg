"""tests for LLMClient.summarize → SummaryResult."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent_lg.llm.client import DefaultLLMClient, SummaryResult


def _make_reply(text: str, output_tokens: int | None) -> MagicMock:
    msg = MagicMock(spec=AIMessage)
    msg.content = text
    msg.usage_metadata = {"output_tokens": output_tokens} if output_tokens is not None else None
    return msg


@pytest.fixture
def chat_mock() -> MagicMock:
    return MagicMock()


@pytest.mark.asyncio
async def test_summarize_returns_summary_result(chat_mock: MagicMock) -> None:
    chat_mock.ainvoke = AsyncMock(return_value=_make_reply("nice summary", 42))
    client = DefaultLLMClient(chat_mock, provider="anthropic")
    result = await client.summarize(
        system="you are a summarizer",
        messages=[HumanMessage(content="did X")],
        trailing_user_prompt="output summary",
    )
    assert isinstance(result, SummaryResult)
    assert result.text == "nice summary"
    assert result.output_tokens == 42


@pytest.mark.asyncio
async def test_summarize_output_tokens_none_when_no_usage(chat_mock: MagicMock) -> None:
    chat_mock.ainvoke = AsyncMock(return_value=_make_reply("summary", None))
    client = DefaultLLMClient(chat_mock, provider="anthropic")
    result = await client.summarize(system="sys", messages=[], trailing_user_prompt="go")
    assert result.output_tokens is None
    assert result.text == "summary"


@pytest.mark.asyncio
async def test_summarize_strips_whitespace(chat_mock: MagicMock) -> None:
    chat_mock.ainvoke = AsyncMock(return_value=_make_reply("  summary  \n", 10))
    client = DefaultLLMClient(chat_mock, provider="anthropic")
    result = await client.summarize(system="s", messages=[], trailing_user_prompt="p")
    assert result.text == "summary"


@pytest.mark.asyncio
async def test_summarize_sends_system_and_trailing(chat_mock: MagicMock) -> None:
    chat_mock.ainvoke = AsyncMock(return_value=_make_reply("ok", 5))
    client = DefaultLLMClient(chat_mock, provider="anthropic")
    await client.summarize(
        system="sys-content",
        messages=[HumanMessage(content="msg")],
        trailing_user_prompt="trailing",
    )
    call_args = chat_mock.ainvoke.call_args[0][0]
    assert isinstance(call_args[0], SystemMessage)
    assert call_args[0].content == "sys-content"
    assert isinstance(call_args[-1], HumanMessage)
    assert call_args[-1].content == "trailing"
