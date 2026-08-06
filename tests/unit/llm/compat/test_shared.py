"""compat/_shared 纯步骤单测。四步是 anthropic/openai 共享的协议合法化原子。"""
from __future__ import annotations

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent_lg.llm.compat._shared import (
    drop_orphan_tool_results,
    ensure_user_terminal,
    normalize_system_to_human,
    repair_orphan_tool_calls,
)


def _tc(name: str, tc_id: str) -> dict:
    return {"name": name, "args": {}, "id": tc_id, "type": "tool_call"}


def test_normalize_system_to_human_converts() -> None:
    msgs: list[BaseMessage] = [SystemMessage(content="summary")]
    out = normalize_system_to_human(msgs)
    assert isinstance(out[0], HumanMessage)
    assert out[0].content == "summary"


def test_normalize_no_system_returns_same_object() -> None:
    msgs: list[BaseMessage] = [HumanMessage(content="q")]
    assert normalize_system_to_human(msgs) is msgs


def test_drop_orphan_tool_results_removes_unmatched() -> None:
    msgs: list[BaseMessage] = [ToolMessage(content="orphan", tool_call_id="x")]
    out = drop_orphan_tool_results(msgs)
    assert out == []


def test_repair_orphan_tool_calls_adds_fake() -> None:
    msgs: list[BaseMessage] = [
        AIMessage(content="", tool_calls=[_tc("read", "1")]),
    ]
    out = repair_orphan_tool_calls(msgs)
    assert isinstance(out[-1], ToolMessage)
    assert out[-1].tool_call_id == "1"
    assert out[-1].status == "error"


def test_ensure_user_terminal_appends_after_ai() -> None:
    msgs: list[BaseMessage] = [HumanMessage(content="q"), AIMessage(content="a")]
    out = ensure_user_terminal(msgs)
    assert isinstance(out[-1], HumanMessage)
    assert len(out) == 3


def test_ensure_user_terminal_noop_after_tool() -> None:
    msgs: list[BaseMessage] = [
        AIMessage(content="", tool_calls=[_tc("read", "1")]),
        ToolMessage(content="ok", tool_call_id="1"),
    ]
    assert ensure_user_terminal(msgs) is msgs
