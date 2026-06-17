"""DefaultLLMClient 单测。

测三件事：
1. call：messages 经 prepare_messages、第一项是 SystemMessage、tools 非空时 bind
2. call_structured：返回三件套被 StructuredResult 包好；system="" 时不前置
3. summarize：trailing_user_prompt 追加为末尾 HumanMessage、返回 strip 后字符串
"""
from __future__ import annotations

from typing import Any, Sequence

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from agent_lg.llm.client import DefaultLLMClient, StructuredResult


class _Verdict(BaseModel):
    decision: str


class _SpyChatModel(FakeMessagesListChatModel):
    """记录每次 ainvoke 的 input、bind_tools 调用。"""

    last_input: list[BaseMessage] | None = None
    bound_tools: Sequence[Any] | None = None
    structured_kwargs: dict[str, Any] | None = None
    structured_responses: list[Any] = []
    bind_kwargs: dict[str, Any] | None = None

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "_SpyChatModel":  # noqa: ARG002
        object.__setattr__(self, "bound_tools", tools)
        return self

    async def ainvoke(self, input: Any, config: Any = None, **kw: Any) -> AIMessage:  # noqa: ARG002
        object.__setattr__(self, "last_input", list(input))
        return await super().ainvoke(input, config, **kw)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable:
        object.__setattr__(self, "structured_kwargs", {"schema": schema, **kwargs})
        responses = self.structured_responses
        owner = self

        class _Stub(Runnable):
            def bind(self, **bind_kw: Any) -> "_Stub":
                object.__setattr__(owner, "bind_kwargs", bind_kw)
                return self

            async def ainvoke(self, input: Any, config: Any = None, **kw: Any) -> Any:  # noqa: ARG002
                object.__setattr__(owner, "last_input", list(input))
                return responses.pop(0)

            def invoke(self, input: Any, config: Any = None, **kw: Any) -> Any:  # noqa: ARG002
                object.__setattr__(owner, "last_input", list(input))
                return responses.pop(0)

        return _Stub()


@pytest.mark.asyncio
async def test_call_prepends_system_and_binds_tools_when_present():
    chat = _SpyChatModel(responses=[AIMessage(content="ok")])
    client = DefaultLLMClient(chat, provider="anthropic")

    sentinel_tool = object()
    reply = await client.call(
        system="SYS",
        messages=[HumanMessage(content="hi")],
        tools=[sentinel_tool],  # type: ignore[list-item]
    )

    assert reply.content == "ok"
    assert chat.last_input is not None
    assert isinstance(chat.last_input[0], SystemMessage)
    assert chat.last_input[0].content == "SYS"
    assert chat.bound_tools == [sentinel_tool]


@pytest.mark.asyncio
async def test_call_skips_bind_tools_when_empty():
    chat = _SpyChatModel(responses=[AIMessage(content="ok")])
    client = DefaultLLMClient(chat, provider="anthropic")

    await client.call(system="SYS", messages=[HumanMessage(content="hi")])

    assert chat.bound_tools is None  # 没调过 bind_tools


@pytest.mark.asyncio
async def test_call_structured_unwraps_include_raw_dict():
    chat = _SpyChatModel(responses=[])
    object.__setattr__(
        chat,
        "structured_responses",
        [{"raw": AIMessage(content="raw"), "parsed": _Verdict(decision="finish"), "parsing_error": None}],
    )
    client = DefaultLLMClient(chat, provider="anthropic")

    result = await client.call_structured(
        schema=_Verdict,
        system="REVIEW",
        messages=[HumanMessage(content="ctx")],
    )

    assert isinstance(result, StructuredResult)
    assert result.parsed is not None and result.parsed.decision == "finish"
    assert result.raw is not None and result.raw.content == "raw"
    assert result.parsing_error is None
    # system 非空 → SystemMessage 前置
    assert isinstance(chat.last_input[0], SystemMessage)
    # bind(stream=False) 被调用
    assert chat.bind_kwargs == {"stream": False}
    # method=function_calling, include_raw=True
    assert chat.structured_kwargs == {
        "schema": _Verdict,
        "method": "function_calling",
        "include_raw": True,
    }


@pytest.mark.asyncio
async def test_call_structured_returns_none_parsed_when_dict_missing_field():
    chat = _SpyChatModel(responses=[])
    err = ValueError("schema mismatch")
    object.__setattr__(
        chat,
        "structured_responses",
        [{"raw": AIMessage(content="garbage"), "parsed": None, "parsing_error": err}],
    )
    client = DefaultLLMClient(chat, provider="anthropic")

    result = await client.call_structured(
        schema=_Verdict,
        system="REVIEW",
        messages=[HumanMessage(content="ctx")],
    )

    assert result.parsed is None
    assert result.raw is not None
    assert result.parsing_error is err


@pytest.mark.asyncio
async def test_call_structured_skips_system_when_empty():
    """reflect 节点旧行为：不传 system，避免给 wire 加空 SystemMessage。"""
    chat = _SpyChatModel(responses=[])
    object.__setattr__(
        chat,
        "structured_responses",
        [{"raw": None, "parsed": _Verdict(decision="finish"), "parsing_error": None}],
    )
    client = DefaultLLMClient(chat, provider="anthropic")

    await client.call_structured(
        schema=_Verdict,
        system="",
        messages=[HumanMessage(content="ctx")],
    )

    # 第一条不是 SystemMessage（旧行为：直接喂 prepared）
    assert chat.last_input is not None
    assert not isinstance(chat.last_input[0], SystemMessage)


@pytest.mark.asyncio
async def test_summarize_appends_trailing_user_prompt_and_strips():
    chat = _SpyChatModel(responses=[AIMessage(content="  summary text  \n")])
    client = DefaultLLMClient(chat, provider="anthropic")

    out = await client.summarize(
        system="SUM",
        messages=[HumanMessage(content="head1")],
        trailing_user_prompt="按模板输出。",
    )

    assert out.text == "summary text"
    assert out.output_tokens is None
    assert chat.last_input is not None
    assert isinstance(chat.last_input[0], SystemMessage)
    assert isinstance(chat.last_input[-1], HumanMessage)
    assert chat.last_input[-1].content == "按模板输出。"


@pytest.mark.asyncio
async def test_call_routes_messages_through_prepare_messages():
    """末尾是 AIMessage（孤儿）会被 anthropic compat 加伪 HumanMessage。

    最简洁的契约断言：传一条只有 AIMessage 的 messages，prepare_messages 会
    在末尾追加占位 HumanMessage。我们读 chat.last_input 后端的最末项确认。
    """
    chat = _SpyChatModel(responses=[AIMessage(content="ok")])
    client = DefaultLLMClient(chat, provider="anthropic")

    await client.call(
        system="SYS",
        messages=[AIMessage(content="dangling")],
    )

    # SystemMessage + AIMessage(dangling) + HumanMessage(伪占位)
    assert chat.last_input is not None
    assert isinstance(chat.last_input[0], SystemMessage)
    assert chat.last_input[-1].__class__.__name__ == "HumanMessage"
