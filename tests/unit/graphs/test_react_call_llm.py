"""_make_call_llm 入口的 prune / transcript-read 行为单元测。

验证：
- 喂给 LLM 的 messages 来自 derive_for_llm(state["transcript"]) → prune
  （Step 5 起，read 路径切到 transcript；不再读 state["messages"]）
- state["transcript"] 不被改动（只动临时拷贝）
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
    ToolResult,
    UserText,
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
    """Helper kept for potential future legacy-shape tests; currently unused."""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {}, "id": cid, "type": "tool_call"}],
    )


def _tool(content: str, name: str = "read_file", cid: str = "c1") -> ToolMessage:
    """Helper kept for potential future legacy-shape tests; currently unused."""
    return ToolMessage(content=content, name=name, tool_call_id=cid)


__all__ = ["_ai_tc", "_tool"]


@pytest.mark.asyncio
async def test_call_llm_prunes_long_old_tool_messages_before_invoke() -> None:
    """3 个 user turn，第一 turn 的 ToolResult 超长 → 被截断后才喂 LLM。

    Step 5 起：state 只在 transcript 上构造历史，messages 字段保留兼容（仍
    在 schema 里），但 call_llm 只看 transcript。
    """
    chat = _CapturingChat(reply=AIMessage(content="ok"))
    node = _make_call_llm(chat, prompt_text="sys")
    long_content = "X" * 3000
    transcript = [
        UserText(content="q1"),
        ToolCall(tool_call_id="c1", tool_name="read_file", args={}),
        ToolResult(
            tool_call_id="c1",
            tool_name="read_file",
            content=long_content,
            status="ok",
        ),
        UserText(content="q2"),
        AssistantText(content="ok"),
        UserText(content="q3"),
        ToolCall(tool_call_id="c2", tool_name="read_file", args={}),
        ToolResult(
            tool_call_id="c2",
            tool_name="read_file",
            content="recent",
            status="ok",
        ),
    ]
    state = {
        "messages": [],
        "transcript": transcript,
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

    # transcript 里那条 ToolResult 应原样不变
    assert transcript[2].content == long_content

    assert "prune_events" in result
    assert len(result["prune_events"]) == 1


@pytest.mark.asyncio
async def test_call_llm_no_prune_no_event_emitted() -> None:
    """单 turn 短 history → prune 没剪到 → 不写 prune_events。"""
    chat = _CapturingChat(reply=AIMessage(content="ok"))
    node = _make_call_llm(chat, prompt_text="sys")
    state = {
        "messages": [],
        "transcript": [UserText(content="hi")],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }

    result = await node(state)

    assert "messages" in result
    assert "prune_events" not in result or result["prune_events"] == []


@pytest.mark.asyncio
async def test_call_llm_invokes_with_derived_messages_from_transcript() -> None:
    """LLM 收到的 messages 是 derive_for_llm(transcript) 的产出。

    构造一个 transcript，断言 ainvoke 收到的 messages 序列形态等价于
    HumanMessage("hi") + AIMessage(tool_call) + ToolMessage("ok") + ...
    且首条是 SystemMessage。
    """
    chat = _CapturingChat(reply=AIMessage(content="done"))
    node = _make_call_llm(chat, prompt_text="sys")
    transcript = [
        UserText(content="hi"),
        AssistantText(content="thinking"),
        ToolCall(tool_call_id="c1", tool_name="echo", args={"text": "x"}),
        ToolResult(
            tool_call_id="c1",
            tool_name="echo",
            content="echo:x",
            status="ok",
        ),
    ]
    state = {
        "messages": [],
        "transcript": transcript,
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }

    await node(state)

    inv = chat.last_messages
    assert inv is not None
    assert isinstance(inv[0], SystemMessage)
    # 后续：HumanMessage("hi") → AIMessage(content="thinking", tool_calls=[c1])
    # → ToolMessage(c1, "echo:x")
    assert isinstance(inv[1], HumanMessage)
    assert inv[1].content == "hi"
    assert isinstance(inv[2], AIMessage)
    assert inv[2].content == "thinking"
    assert len(inv[2].tool_calls) == 1
    assert inv[2].tool_calls[0]["id"] == "c1"
    assert isinstance(inv[3], ToolMessage)
    assert inv[3].tool_call_id == "c1"
    assert inv[3].content == "echo:x"


@pytest.mark.asyncio
async def test_call_llm_does_not_read_state_messages_field() -> None:
    """call_llm 不再读 state["messages"]。

    构造 transcript = [UserText("real")] 与 messages = [HumanMessage("noise")
    + 一些 final AIMessage(无 tool_calls)]。如果 call_llm 还在读 messages，
    末尾是 final AIMessage 会触发头断言 RuntimeError；只要不抛说明已切到
    transcript。
    """
    chat = _CapturingChat(reply=AIMessage(content="ok"))
    node = _make_call_llm(chat, prompt_text="sys")
    state = {
        # messages 含一个 final AIMessage——若 call_llm 还在读这里会抛
        "messages": [
            HumanMessage(content="noise"),
            AIMessage(content="this would trip the head assertion"),
        ],
        "transcript": [UserText(content="real")],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }
    # 不应抛——因为 transcript 末尾是 UserText（合法）
    await node(state)
    inv = chat.last_messages
    assert inv is not None
    # 应该看不到 "noise"（来自 messages，不是 transcript）
    contents = [getattr(m, "content", "") for m in inv]
    assert "noise" not in contents
    assert any(c == "real" for c in contents)


# ----- transcript 双写（Step 4a） -----


def _base_state(transcript_user: str = "hi") -> dict[str, Any]:
    """造一个最小合法 state：transcript 末尾是 UserText（合法形态）。"""
    return {
        "messages": [],
        "transcript": [UserText(content=transcript_user)],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }


@pytest.mark.asyncio
async def test_call_llm_returns_transcript_key() -> None:
    """每次 return 都必须含 transcript（reducer 是 operator.add，空也得给）。"""
    chat = _CapturingChat(reply=AIMessage(content="ok"))
    node = _make_call_llm(chat, prompt_text="sys")
    result = await node(_base_state())
    assert "transcript" in result
    assert isinstance(result["transcript"], list)


@pytest.mark.asyncio
async def test_call_llm_transcript_starts_with_step_start() -> None:
    """StepStart 必须在调 LLM 之前写入，所以是 transcript 第一项。"""
    chat = _CapturingChat(reply=AIMessage(content="ok"))
    node = _make_call_llm(chat, prompt_text="sys")
    result = await node(_base_state())
    parts = result["transcript"]
    assert len(parts) >= 1
    assert isinstance(parts[0], StepStart)


@pytest.mark.asyncio
async def test_call_llm_text_reply_appends_assistant_text_and_step_finish() -> None:
    """无 tool_calls 的 reply → [StepStart, AssistantText, StepFinish(normal)]."""
    chat = _CapturingChat(reply=AIMessage(content="answer"))
    node = _make_call_llm(chat, prompt_text="sys")
    result = await node(_base_state())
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
    result = await node(_base_state())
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
    result = await node(_base_state())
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
    result = await node(_base_state())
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
    result = await node(_base_state())
    projected = parts_to_messages(result["transcript"])
    returned = result["messages"]
    assert len(projected) == len(returned) == 1
    assert isinstance(projected[0], AIMessage)
    assert projected[0].content == returned[0].content
    assert len(projected[0].tool_calls) == len(returned[0].tool_calls) == 2
    proj_ids = [tc["id"] for tc in projected[0].tool_calls]
    ret_ids = [tc["id"] for tc in returned[0].tool_calls]
    assert proj_ids == ret_ids
