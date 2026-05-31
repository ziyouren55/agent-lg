"""initial_react_state 工厂测试。"""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from agent_lg.graphs.state import initial_react_state


async def test_initial_react_state_shape() -> None:
    s = initial_react_state("hello")
    assert s["reflection_count"] == 0
    assert s["reflection_events"] == []
    msgs = s["messages"]
    assert len(msgs) == 1
    assert isinstance(msgs[0], HumanMessage)
    assert msgs[0].content == "hello"


async def test_initial_react_state_returns_fresh_lists() -> None:
    """两次调用返回独立 reflection_events 列表，不能共享引用。"""
    a = initial_react_state("x")
    b = initial_react_state("y")
    a["reflection_events"].append({"foo": "bar"})  # type: ignore[arg-type]
    assert b["reflection_events"] == []
