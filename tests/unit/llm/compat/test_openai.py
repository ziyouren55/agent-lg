"""OpenAI 协议合法化单测。断言与 test_anthropic.py 平行。"""
from __future__ import annotations

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent_lg.llm.compat.openai import ensure_protocol_legal


def _tc(name: str, tc_id: str) -> dict:
    return {"name": name, "args": {}, "id": tc_id, "type": "tool_call"}


def test_empty_returns_empty() -> None:
    assert ensure_protocol_legal([]) == []


def test_system_normalized_to_human() -> None:
    msgs: list[BaseMessage] = [HumanMessage(content="q"), SystemMessage(content="bg")]
    out = ensure_protocol_legal(msgs)
    assert all(not isinstance(m, SystemMessage) for m in out)


def test_orphan_tool_result_dropped() -> None:
    msgs: list[BaseMessage] = [
        HumanMessage(content="q"),
        ToolMessage(content="orphan", tool_call_id="x"),
    ]
    out = ensure_protocol_legal(msgs)
    assert all(not isinstance(m, ToolMessage) for m in out)


def test_orphan_tool_call_repaired() -> None:
    msgs: list[BaseMessage] = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[_tc("read", "1")]),
    ]
    out = ensure_protocol_legal(msgs)
    tool_msgs = [m for m in out if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "1"


def test_appends_user_terminal_after_ai() -> None:
    msgs: list[BaseMessage] = [HumanMessage(content="q"), AIMessage(content="a")]
    out = ensure_protocol_legal(msgs)
    assert isinstance(out[-1], HumanMessage)
