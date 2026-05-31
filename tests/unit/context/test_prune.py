"""prune_for_llm 纯函数单元测。

case 列表：
1. 空 messages → 原样返回 + changed=False
2. 只有 1 个 user turn（不足 keep_turns=2）→ 原样返回 + changed=False
3. 3 个 user turn，head 里 ToolMessage 短于 max_chars → 不截断 + changed=False
4. 3 个 user turn，head 里 ToolMessage 长于 max_chars → 截断 + 标记 + stats 准确
5. head 里有 task_write ToolMessage（超长）→ 不截断 + protected_tools_hit 命中
6. tail 里的 ToolMessage 不论多长都不动
7. 多个超长非保护 ToolMessage → chars_saved 累加正确
8. 截断后的 ToolMessage 仍保留 tool_call_id 与 name（OpenAI 协议要求）
"""

from __future__ import annotations

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent_lg.context.prune import PruneStats, prune_for_llm


def _ai_with_tool_call(name: str, call_id: str = "c1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {}, "id": call_id, "type": "tool_call"}],
    )


def _tool_msg(content: str, name: str = "read_file", call_id: str = "c1") -> ToolMessage:
    return ToolMessage(content=content, name=name, tool_call_id=call_id)


def test_empty_messages_returns_unchanged() -> None:
    out, stats = prune_for_llm([])
    assert out == []
    assert stats.changed is False
    assert stats.original_message_count == 0


def test_single_user_turn_under_threshold_unchanged() -> None:
    msgs = [HumanMessage(content="hi"), AIMessage(content="hello")]
    out, stats = prune_for_llm(msgs, keep_turns=2)
    assert out == msgs
    assert stats.changed is False
    assert stats.turns_kept_intact == 1


def test_short_tool_messages_in_head_not_truncated() -> None:
    msgs = [
        HumanMessage(content="q1"),
        _ai_with_tool_call("read_file", "c1"),
        _tool_msg("short content", call_id="c1"),
        HumanMessage(content="q2"),
        AIMessage(content="ok"),
        HumanMessage(content="q3"),
        AIMessage(content="done"),
    ]
    out, stats = prune_for_llm(msgs, keep_turns=2, tool_output_max_chars=2000)
    assert stats.changed is False
    assert stats.truncated_tool_messages == 0
    assert out[2].content == "short content"


def test_long_tool_message_in_head_truncated_with_marker() -> None:
    long_content = "X" * 3000
    msgs = [
        HumanMessage(content="q1"),
        _ai_with_tool_call("read_file", "c1"),
        _tool_msg(long_content, call_id="c1"),
        HumanMessage(content="q2"),
        AIMessage(content="ok"),
        HumanMessage(content="q3"),
        AIMessage(content="done"),
    ]
    out, stats = prune_for_llm(msgs, keep_turns=2, tool_output_max_chars=2000)
    assert stats.changed is True
    assert stats.truncated_tool_messages == 1
    truncated = out[2]
    assert isinstance(truncated, ToolMessage)
    assert truncated.content.startswith("X" * 2000)
    assert "[truncated, original 3000 chars]" in truncated.content
    assert truncated.tool_call_id == "c1"
    assert truncated.name == "read_file"
    assert stats.chars_saved == 3000 - len(truncated.content)


def test_protected_tool_in_head_not_truncated() -> None:
    long_content = "Y" * 3000
    msgs = [
        HumanMessage(content="q1"),
        _ai_with_tool_call("task_write", "c1"),
        _tool_msg(long_content, name="task_write", call_id="c1"),
        HumanMessage(content="q2"),
        AIMessage(content="ok"),
        HumanMessage(content="q3"),
        AIMessage(content="done"),
    ]
    out, stats = prune_for_llm(
        msgs,
        keep_turns=2,
        tool_output_max_chars=2000,
        protected_tools=frozenset({"task_write"}),
    )
    assert stats.truncated_tool_messages == 0
    assert "task_write" in stats.protected_tools_hit
    assert out[2].content == long_content


def test_tail_tool_messages_never_truncated() -> None:
    long_content = "Z" * 5000
    msgs = [
        HumanMessage(content="q1"),
        AIMessage(content="ok"),
        HumanMessage(content="q2"),
        _ai_with_tool_call("read_file", "c2"),
        _tool_msg(long_content, call_id="c2"),
        HumanMessage(content="q3"),
        _ai_with_tool_call("read_file", "c3"),
        _tool_msg(long_content, call_id="c3"),
    ]
    out, stats = prune_for_llm(msgs, keep_turns=2, tool_output_max_chars=2000)
    assert stats.truncated_tool_messages == 0
    # tail 起点是倒数第 2 个 HumanMessage（"q2"）的位置
    # tail 里的两条 ToolMessage 应原样保留
    assert any(m.content == long_content for m in out)


def test_multiple_long_tool_messages_chars_saved_accumulates() -> None:
    msgs = [
        HumanMessage(content="q1"),
        _ai_with_tool_call("read_file", "c1"),
        _tool_msg("A" * 3000, call_id="c1"),
        _ai_with_tool_call("read_file", "c2"),
        _tool_msg("B" * 4000, call_id="c2"),
        HumanMessage(content="q2"),
        AIMessage(content="ok"),
        HumanMessage(content="q3"),
        AIMessage(content="done"),
    ]
    out, stats = prune_for_llm(msgs, keep_turns=2, tool_output_max_chars=2000)
    assert stats.truncated_tool_messages == 2
    assert stats.chars_saved > 0
    # 两条都被截断到带标记格式（2000 + 标记字符），所以总节省至少 ~3000
    assert stats.chars_saved >= 2900


def test_system_messages_in_head_passed_through() -> None:
    """非 ToolMessage（SystemMessage / AIMessage / HumanMessage）原样保留。"""
    msgs = [
        HumanMessage(content="q1"),
        SystemMessage(content="some system note"),
        AIMessage(content="ok"),
        HumanMessage(content="q2"),
        AIMessage(content="ok2"),
        HumanMessage(content="q3"),
        AIMessage(content="done"),
    ]
    out, stats = prune_for_llm(msgs, keep_turns=2)
    assert any(isinstance(m, SystemMessage) for m in out)
    assert stats.truncated_tool_messages == 0
