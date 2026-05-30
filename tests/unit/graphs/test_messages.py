"""ensure_user_terminal 归一函数测试。"""

from __future__ import annotations

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent_lg.graphs._messages import ensure_user_terminal


def test_ensure_user_terminal_no_op_when_ends_with_human() -> None:
    msgs = [AIMessage(content="hi"), HumanMessage(content="user")]
    out = ensure_user_terminal(msgs)
    assert out is msgs


def test_ensure_user_terminal_no_op_when_ends_with_tool() -> None:
    msgs = [
        AIMessage(content="", tool_calls=[
            {"name": "read_file", "args": {}, "id": "1", "type": "tool_call"},
        ]),
        ToolMessage(content="ok", tool_call_id="1"),
    ]
    out = ensure_user_terminal(msgs)
    assert out is msgs


def test_ensure_user_terminal_appends_when_ends_with_ai() -> None:
    msgs = [HumanMessage(content="q"), AIMessage(content="answer")]
    out = ensure_user_terminal(msgs)
    assert out is not msgs
    assert len(out) == len(msgs) + 1
    assert isinstance(out[-1], HumanMessage)
    assert out[-1].content
    # 原列表未被改动
    assert len(msgs) == 2


def test_ensure_user_terminal_appends_when_ends_with_system() -> None:
    """SystemMessage 也不算 user terminal——Anthropic 把 system 合并到顶层
    system 字段，留在 messages 里 langchain 的翻译路径不一定能正确处理。
    保守：当作非 user 终结，追加占位。"""
    msgs = [HumanMessage(content="q"), SystemMessage(content="reflection hint")]
    out = ensure_user_terminal(msgs)
    assert isinstance(out[-1], HumanMessage)
    assert len(out) == 3


def test_ensure_user_terminal_passes_through_empty() -> None:
    """空列表原样返回——让上层报错，不在归一层兜。"""
    out = ensure_user_terminal([])
    assert out == []
