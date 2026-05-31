"""parts_from_ai_message 单测。

确认 LLM 回包到 Part 序列的拆解：
- 纯文本 reply → 单个 AssistantText
- 纯 tool_calls reply → 多个 ToolCall（无前导 AssistantText）
- 混合 reply → AssistantText + ToolCall*
- 空 reply → 空列表（不 raise，由上层决定语义）
- tool_call 字段（id / name / args）原样传递
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from agent_lg.transcript import (
    AssistantText,
    ToolCall,
    parts_from_ai_message,
)


def test_text_only_reply_yields_single_assistant_text() -> None:
    msg = AIMessage(content="hello")
    parts = parts_from_ai_message(msg)
    assert len(parts) == 1
    assert isinstance(parts[0], AssistantText)
    assert parts[0].content == "hello"


def test_tool_calls_only_yields_tool_call_parts_no_assistant_text() -> None:
    msg = AIMessage(
        content="",
        tool_calls=[
            {"id": "c1", "name": "read_file", "args": {"path": "/x"}, "type": "tool_call"},
        ],
    )
    parts = parts_from_ai_message(msg)
    assert len(parts) == 1
    assert isinstance(parts[0], ToolCall)
    assert parts[0].tool_call_id == "c1"
    assert parts[0].tool_name == "read_file"
    assert parts[0].args == {"path": "/x"}


def test_mixed_content_and_tool_calls_yields_text_then_calls() -> None:
    msg = AIMessage(
        content="thinking",
        tool_calls=[
            {"id": "c1", "name": "read_file", "args": {"path": "/a"}, "type": "tool_call"},
            {"id": "c2", "name": "write_file", "args": {"path": "/b", "data": "x"}, "type": "tool_call"},
        ],
    )
    parts = parts_from_ai_message(msg)
    assert len(parts) == 3
    assert isinstance(parts[0], AssistantText)
    assert parts[0].content == "thinking"
    assert isinstance(parts[1], ToolCall)
    assert parts[1].tool_call_id == "c1"
    assert parts[1].tool_name == "read_file"
    assert parts[1].args == {"path": "/a"}
    assert isinstance(parts[2], ToolCall)
    assert parts[2].tool_call_id == "c2"
    assert parts[2].tool_name == "write_file"
    assert parts[2].args == {"path": "/b", "data": "x"}


def test_empty_content_no_tool_calls_returns_empty_list() -> None:
    msg = AIMessage(content="", tool_calls=[])
    parts = parts_from_ai_message(msg)
    assert parts == []


def test_non_string_content_treated_as_empty() -> None:
    """Anthropic 偶尔回 list-of-blocks；目前按空串处理（不 raise）。"""
    msg = AIMessage(
        content=[{"type": "text", "text": "x"}],  # type: ignore[arg-type]
        tool_calls=[
            {"id": "c1", "name": "t", "args": {}, "type": "tool_call"},
        ],
    )
    parts = parts_from_ai_message(msg)
    # 没有 AssistantText（content 非 str），只有 ToolCall
    assert len(parts) == 1
    assert isinstance(parts[0], ToolCall)
