"""_make_call_llm 入口的 prune 行为单元测。

验证：
- 喂给 LLM 的 messages 是经过 prune_for_llm 处理的（mock chat 捕获入参）
- state["messages"] 不被改动（只动临时拷贝）
- 当 prune 真的剪到东西时，返回 dict 含 prune_events；没剪时不含
- 返回 dict 双写 transcript：StepStart 在头，AssistantText/ToolCall 紧跟，
  无 tool_calls 时尾部追加 StepFinish；与 messages 投影等价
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
from agent_lg.transcript import (
    AssistantText,
    StepFinish,
    StepStart,
    ToolCall,
    parts_to_messages,
)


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


# ----- transcript 双写（Step 4a） -----


def _base_state(messages: list[Any]) -> dict[str, Any]:
    return {
        "messages": messages,
        "transcript": [],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }


@pytest.mark.asyncio
async def test_call_llm_returns_transcript_key() -> None:
    """每次 return 都必须含 transcript（reducer 是 operator.add，空也得给）。"""
    chat = _CapturingChat(reply=AIMessage(content="ok"))
    node = _make_call_llm(chat, prompt_text="sys")
    result = await node(_base_state([HumanMessage(content="hi")]))
    assert "transcript" in result
    assert isinstance(result["transcript"], list)


@pytest.mark.asyncio
async def test_call_llm_transcript_starts_with_step_start() -> None:
    """StepStart 必须在调 LLM 之前写入，所以是 transcript 第一项。"""
    chat = _CapturingChat(reply=AIMessage(content="ok"))
    node = _make_call_llm(chat, prompt_text="sys")
    result = await node(_base_state([HumanMessage(content="hi")]))
    parts = result["transcript"]
    assert len(parts) >= 1
    assert isinstance(parts[0], StepStart)


@pytest.mark.asyncio
async def test_call_llm_text_reply_appends_assistant_text_and_step_finish() -> None:
    """无 tool_calls 的 reply → [StepStart, AssistantText, StepFinish(normal)]."""
    chat = _CapturingChat(reply=AIMessage(content="answer"))
    node = _make_call_llm(chat, prompt_text="sys")
    result = await node(_base_state([HumanMessage(content="hi")]))
    parts = result["transcript"]
    assert len(parts) == 3
    assert isinstance(parts[0], StepStart)
    assert isinstance(parts[1], AssistantText)
    assert parts[1].content == "answer"
    assert isinstance(parts[2], StepFinish)
    assert parts[2].reason == "normal"


@pytest.mark.asyncio
async def test_call_llm_tool_calls_reply_no_step_finish() -> None:
    """有 tool_calls 的 reply → [StepStart, ToolCall*]，不写 StepFinish。"""
    reply = AIMessage(
        content="",
        tool_calls=[
            {"id": "c1", "name": "read_file", "args": {"path": "/x"}, "type": "tool_call"},
        ],
    )
    chat = _CapturingChat(reply=reply)
    node = _make_call_llm(chat, prompt_text="sys")
    result = await node(_base_state([HumanMessage(content="hi")]))
    parts = result["transcript"]
    assert isinstance(parts[0], StepStart)
    assert isinstance(parts[1], ToolCall)
    assert parts[1].tool_call_id == "c1"
    assert parts[1].tool_name == "read_file"
    assert parts[1].args == {"path": "/x"}
    assert not any(isinstance(p, StepFinish) for p in parts)


@pytest.mark.asyncio
async def test_call_llm_mixed_text_and_tool_calls_reply() -> None:
    """混合 reply → [StepStart, AssistantText, ToolCall*]，无 StepFinish。"""
    reply = AIMessage(
        content="thinking",
        tool_calls=[
            {"id": "c1", "name": "read_file", "args": {}, "type": "tool_call"},
            {"id": "c2", "name": "write_file", "args": {"x": 1}, "type": "tool_call"},
        ],
    )
    chat = _CapturingChat(reply=reply)
    node = _make_call_llm(chat, prompt_text="sys")
    result = await node(_base_state([HumanMessage(content="hi")]))
    parts = result["transcript"]
    assert len(parts) == 4
    assert isinstance(parts[0], StepStart)
    assert isinstance(parts[1], AssistantText)
    assert parts[1].content == "thinking"
    assert isinstance(parts[2], ToolCall)
    assert parts[2].tool_call_id == "c1"
    assert isinstance(parts[3], ToolCall)
    assert parts[3].tool_call_id == "c2"
    assert not any(isinstance(p, StepFinish) for p in parts)


@pytest.mark.asyncio
async def test_call_llm_transcript_projects_back_to_returned_messages_text_only() -> None:
    """等价性：parts_to_messages(transcript) 与 returned messages 结构一致。

    纯文本 reply：transcript 投影出 1 条 AIMessage，等于 result["messages"]。
    """
    chat = _CapturingChat(reply=AIMessage(content="answer"))
    node = _make_call_llm(chat, prompt_text="sys")
    result = await node(_base_state([HumanMessage(content="hi")]))
    projected = parts_to_messages(result["transcript"])
    returned = result["messages"]
    assert len(projected) == len(returned)
    assert isinstance(projected[0], AIMessage)
    assert projected[0].content == returned[0].content
    assert not projected[0].tool_calls
    assert not returned[0].tool_calls


@pytest.mark.asyncio
async def test_call_llm_transcript_projects_back_to_returned_messages_with_tool_calls() -> None:
    """等价性：tool_calls reply 走投影后仍是单条 AIMessage(tool_calls=...)。"""
    reply = AIMessage(
        content="thinking",
        tool_calls=[
            {"id": "c1", "name": "read_file", "args": {"p": "/x"}, "type": "tool_call"},
            {"id": "c2", "name": "write_file", "args": {"p": "/y"}, "type": "tool_call"},
        ],
    )
    chat = _CapturingChat(reply=reply)
    node = _make_call_llm(chat, prompt_text="sys")
    result = await node(_base_state([HumanMessage(content="hi")]))
    projected = parts_to_messages(result["transcript"])
    returned = result["messages"]
    assert len(projected) == len(returned) == 1
    assert isinstance(projected[0], AIMessage)
    assert projected[0].content == returned[0].content
    assert len(projected[0].tool_calls) == len(returned[0].tool_calls) == 2
    proj_ids = [tc["id"] for tc in projected[0].tool_calls]
    ret_ids = [tc["id"] for tc in returned[0].tool_calls]
    assert proj_ids == ret_ids
