"""_make_call_llm 入口的 prune 行为单元测。

验证：
- 喂给 LLM 的 messages 是经过 prune_for_llm 处理的（mock chat 捕获入参）
- state["messages"] 不被改动（只动临时拷贝）
- 当 prune 真的剪到东西时，返回 dict 含 prune_events；没剪时不含
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent_lg.graphs.react import _make_call_llm


class _CapturingChat:
    """记录最后一次 ainvoke 的 messages 入参，回放预设 AIMessage。"""

    def __init__(self, reply: AIMessage) -> None:
        self.reply = reply
        self.last_messages: list[Any] | None = None

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.last_messages = messages
        return self.reply


def _ai_tc(name: str, cid: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {}, "id": cid, "type": "tool_call"}],
    )


def _tool(content: str, name: str = "read_file", cid: str = "c1") -> ToolMessage:
    return ToolMessage(content=content, name=name, tool_call_id=cid)


@pytest.mark.asyncio
async def test_call_llm_prunes_long_old_tool_messages_before_invoke() -> None:
    """3 个 user turn，第一 turn 的 ToolMessage 超长 → 被截断后才喂 LLM。"""
    chat = _CapturingChat(reply=AIMessage(content="ok"))
    node = _make_call_llm(chat, prompt_text="sys")
    long_content = "X" * 3000
    msgs = [
        HumanMessage(content="q1"),
        _ai_tc("read_file", "c1"),
        _tool(long_content, cid="c1"),
        HumanMessage(content="q2"),
        AIMessage(content="ok"),
        HumanMessage(content="q3"),
        _tool("recent", cid="c2"),
    ]
    state = {
        "messages": msgs,
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }

    result = await node(state)

    assert chat.last_messages is not None
    assert isinstance(chat.last_messages[0], SystemMessage)
    tool_in_invoke = next(
        (
            m
            for m in chat.last_messages
            if isinstance(m, ToolMessage) and m.tool_call_id == "c1"
        ),
        None,
    )
    assert tool_in_invoke is not None
    assert "[truncated, original 3000 chars]" in tool_in_invoke.content

    assert msgs[2].content == long_content

    assert "prune_events" in result
    assert len(result["prune_events"]) == 1


@pytest.mark.asyncio
async def test_call_llm_no_prune_no_event_emitted() -> None:
    """单 turn 短 history → prune 没剪到 → 不写 prune_events。"""
    chat = _CapturingChat(reply=AIMessage(content="ok"))
    node = _make_call_llm(chat, prompt_text="sys")
    state = {
        "messages": [HumanMessage(content="hi")],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }

    result = await node(state)

    assert "messages" in result
    assert "prune_events" not in result or result["prune_events"] == []
