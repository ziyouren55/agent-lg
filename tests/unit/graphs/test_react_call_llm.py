"""_make_call_llm 入口的 prune / transcript-read 行为单元测。

验证：
- 喂给 LLM 的 messages 来自 derive_for_llm(state["transcript"]) → prune
  （Step 5 起，read 路径切到 transcript；Step 8.3 起 state 不再有 messages 字段）
- state["transcript"] 不被改动（只动临时拷贝）
- 当 prune 真的剪到东西时，返回 dict 含 prune_events；没剪时不含
- 返回 dict 写 transcript：StepStart 在头，AssistantText/ToolCall 紧跟，
  无 tool_calls 时尾部追加 TurnEnd

PR2 起：节点接 LLMClient 而非 Runnable chat。本测试用 _FakeClient 直接
mock LLMClient.call，断言传入的 system / messages / tools。
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)

from agent_lg.graphs.react import _make_call_llm
from agent_lg.transcript import (
    AssistantText,
    TurnEnd,
    StepStart,
    ToolCall,
    ToolResult,
    UserText,
)


class _FakeClient:
    """LLMClient.call 的最简 fake：记录最后一次调用的 system/messages/tools，
    回放预设 AIMessage。call_structured / summarize 在 call_llm 节点不会被调到。
    """

    def __init__(self, reply: AIMessage) -> None:
        self.reply = reply
        self.last_call: dict[str, Any] | None = None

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

    Step 5 起：state 只在 transcript 上构造历史。Step 8.3 起 messages 字段
    已从 schema 移除。
    """
    client = _FakeClient(reply=AIMessage(content="ok"))
    node = _make_call_llm(client, "sys", [])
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
        "transcript": transcript,
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }

    result = await node(state)

    assert client.last_call is not None
    assert client.last_call["system"] == "sys"
    msgs = client.last_call["messages"]
    tool_in_invoke = next(
        (
            m
            for m in msgs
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
    client = _FakeClient(reply=AIMessage(content="ok"))
    node = _make_call_llm(client, "sys", [])
    state = {
        "transcript": [UserText(content="hi")],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }

    result = await node(state)

    assert "transcript" in result
    assert "prune_events" not in result or result["prune_events"] == []


@pytest.mark.asyncio
async def test_call_llm_invokes_with_derived_messages_from_transcript() -> None:
    """LLM 收到的 messages 是 derive_for_llm(transcript) 的产出。

    构造一个 transcript，断言 client.call 收到的 messages 序列形态等价于
    HumanMessage("hi") + AIMessage(tool_call) + ToolMessage("ok")。
    system 通过 system 形参传入而不再前置在 messages 头部（PR2 之后由
    DefaultLLMClient.call 内部前置 SystemMessage）。
    """
    client = _FakeClient(reply=AIMessage(content="done"))
    node = _make_call_llm(client, "sys", [])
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
        "transcript": transcript,
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }

    await node(state)

    assert client.last_call is not None
    assert client.last_call["system"] == "sys"
    inv = client.last_call["messages"]
    # HumanMessage("hi") → AIMessage(content="thinking", tool_calls=[c1])
    # → ToolMessage(c1, "echo:x")
    assert isinstance(inv[0], HumanMessage)
    assert inv[0].content == "hi"
    assert isinstance(inv[1], AIMessage)
    assert inv[1].content == "thinking"
    assert len(inv[1].tool_calls) == 1
    assert inv[1].tool_calls[0]["id"] == "c1"
    assert isinstance(inv[2], ToolMessage)
    assert inv[2].tool_call_id == "c1"
    assert inv[2].content == "echo:x"


@pytest.mark.asyncio
async def test_call_llm_reads_only_transcript_field() -> None:
    """call_llm 只读 state["transcript"]，状态没有其他历史来源。

    构造仅有 transcript 的最小 state，断言 LLM 收到的 messages 来自 transcript。
    """
    client = _FakeClient(reply=AIMessage(content="ok"))
    node = _make_call_llm(client, "sys", [])
    state = {
        "transcript": [UserText(content="real")],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }
    # 不应抛——因为 transcript 末尾是 UserText（合法）
    await node(state)
    assert client.last_call is not None
    inv = client.last_call["messages"]
    contents = [getattr(m, "content", "") for m in inv]
    assert any(c == "real" for c in contents)


@pytest.mark.asyncio
async def test_call_llm_passes_tools_to_client() -> None:
    """tools 参数透传到 client.call —— bind_tools 由 client 内部处理。"""
    client = _FakeClient(reply=AIMessage(content="ok"))
    sentinel_tool = object()
    node = _make_call_llm(client, "sys", [sentinel_tool])  # type: ignore[list-item]
    state = {
        "transcript": [UserText(content="hi")],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }

    await node(state)

    assert client.last_call is not None
    assert client.last_call["tools"] == [sentinel_tool]


# ----- transcript 双写（Step 4a） -----


def _base_state(transcript_user: str = "hi") -> dict[str, Any]:
    """造一个最小合法 state：transcript 末尾是 UserText（合法形态）。"""
    return {
        "transcript": [UserText(content=transcript_user)],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }


@pytest.mark.asyncio
async def test_call_llm_returns_transcript_key() -> None:
    """每次 return 都必须含 transcript（reducer 是 operator.add，空也得给）。"""
    client = _FakeClient(reply=AIMessage(content="ok"))
    node = _make_call_llm(client, "sys", [])
    result = await node(_base_state())
    assert "transcript" in result
    assert isinstance(result["transcript"], list)


@pytest.mark.asyncio
async def test_call_llm_transcript_starts_with_step_start() -> None:
    """StepStart 必须在调 LLM 之前写入，所以是 transcript 第一项。"""
    client = _FakeClient(reply=AIMessage(content="ok"))
    node = _make_call_llm(client, "sys", [])
    result = await node(_base_state())
    parts = result["transcript"]
    assert len(parts) >= 1
    assert isinstance(parts[0], StepStart)


@pytest.mark.asyncio
async def test_call_llm_text_reply_appends_assistant_text_and_turn_end() -> None:
    """无 tool_calls 的 reply → [StepStart, AssistantText, TurnEnd(normal)]."""
    client = _FakeClient(reply=AIMessage(content="answer"))
    node = _make_call_llm(client, "sys", [])
    result = await node(_base_state())
    parts = result["transcript"]
    assert len(parts) == 3
    assert isinstance(parts[0], StepStart)
    assert isinstance(parts[1], AssistantText)
    assert parts[1].content == "answer"
    assert isinstance(parts[2], TurnEnd)
    assert parts[2].reason == "normal"


@pytest.mark.asyncio
async def test_call_llm_tool_calls_reply_no_turn_end() -> None:
    """有 tool_calls 的 reply → [StepStart, ToolCall*]，不写 TurnEnd。"""
    reply = AIMessage(
        content="",
        tool_calls=[
            {"id": "c1", "name": "read_file", "args": {"path": "/x"}, "type": "tool_call"},
        ],
    )
    client = _FakeClient(reply=reply)
    node = _make_call_llm(client, "sys", [])
    result = await node(_base_state())
    parts = result["transcript"]
    assert isinstance(parts[0], StepStart)
    assert isinstance(parts[1], ToolCall)
    assert parts[1].tool_call_id == "c1"
    assert parts[1].tool_name == "read_file"
    assert parts[1].args == {"path": "/x"}
    assert not any(isinstance(p, TurnEnd) for p in parts)


@pytest.mark.asyncio
async def test_call_llm_mixed_text_and_tool_calls_reply() -> None:
    """混合 reply → [StepStart, AssistantText, ToolCall*]，无 TurnEnd。"""
    reply = AIMessage(
        content="thinking",
        tool_calls=[
            {"id": "c1", "name": "read_file", "args": {}, "type": "tool_call"},
            {"id": "c2", "name": "write_file", "args": {"x": 1}, "type": "tool_call"},
        ],
    )
    client = _FakeClient(reply=reply)
    node = _make_call_llm(client, "sys", [])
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
    assert not any(isinstance(p, TurnEnd) for p in parts)


@pytest.mark.asyncio
async def test_call_llm_writes_last_input_tokens_from_usage_metadata() -> None:
    """LLM 回 usage_metadata 里的 input_tokens 写到 state。"""
    reply = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": 1234,
            "output_tokens": 56,
            "total_tokens": 1290,
        },
    )
    client = _FakeClient(reply=reply)
    node = _make_call_llm(client, "sys", [])
    result = await node(_base_state())
    assert result["last_input_tokens"] == 1234


@pytest.mark.asyncio
async def test_call_llm_writes_zero_when_usage_metadata_missing() -> None:
    """usage_metadata=None → last_input_tokens=0 (降级路径前置条件)。"""
    reply = AIMessage(content="ok")
    client = _FakeClient(reply=reply)
    node = _make_call_llm(client, "sys", [])
    result = await node(_base_state())
    assert result["last_input_tokens"] == 0


@pytest.mark.asyncio
async def test_call_llm_writes_zero_when_input_tokens_invalid() -> None:
    """usage_metadata.input_tokens 不是正整数 → 0 (防御异常 provider 输出)。

    用 model_construct 绕开 pydantic 校验直接塞 None,模拟 provider 端
    返回畸形 usage 的情形（直接 AIMessage(...) 会被 pydantic 拒掉）。
    """
    reply = AIMessage.model_construct(
        content="ok",
        usage_metadata={"input_tokens": None, "output_tokens": 0, "total_tokens": 0},  # type: ignore[typeddict-item]
    )
    client = _FakeClient(reply=reply)
    node = _make_call_llm(client, "sys", [])
    result = await node(_base_state())
    assert result["last_input_tokens"] == 0
