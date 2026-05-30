"""Reflect 节点单元测试。

reflect_node 是纯函数：输入 state，输出 update dict。LLM 调用通过
FakeWithStructured stub 出来；no live LLM、no console、no IO。
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable

from agent_lg.graphs.reflection.node import make_reflect_node
from agent_lg.graphs.reflection.schema import ReflectionVerdict


class FakeWithStructured(FakeMessagesListChatModel):
    """FakeMessagesListChatModel 默认不实现 with_structured_output。

    给 reflect_node 测试用：构造时传入要返回的 ReflectionVerdict 列表，
    with_structured_output(...).ainvoke(...) 按序弹出。"""

    def __init__(self, *args: Any, structured_responses: list | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "_structured_responses", list(structured_responses or []))

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable:  # noqa: ARG002
        responses = self._structured_responses

        class _Stub(Runnable):
            async def ainvoke(self, input: Any, config: Any = None, **kw: Any) -> Any:  # noqa: ARG002
                return responses.pop(0)

            def invoke(self, input: Any, config: Any = None, **kw: Any) -> Any:  # noqa: ARG002
                return responses.pop(0)

        return _Stub()


def _state(messages: list, reflection_count: int = 0) -> dict:
    return {
        "messages": messages,
        "reflection_count": reflection_count,
        "reflection_events": [],
    }


def _ai_with_tool(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def _tool_error(content: str, tool_call_id: str, name: str = "read_file") -> ToolMessage:
    return ToolMessage(content=content, tool_call_id=tool_call_id, name=name, status="error")


def _make_node(verdict: ReflectionVerdict):
    """工厂助手：起一个 reflect_node，stub LLM 返回指定 verdict。"""
    fake = FakeWithStructured(
        responses=[],  # ainvoke 走 with_structured_output stub，原始 responses 不会被消费
        structured_responses=[verdict],
    )
    return make_reflect_node(fake)


async def test_reflect_node_increments_count() -> None:
    node = _make_node(ReflectionVerdict(
        judgment="on_track",
        reasoning="ok",
        suggested_action="continue",
    ))
    state = _state([HumanMessage(content="x")], reflection_count=0)
    update = await node(state)
    assert update["reflection_count"] == 1


async def test_reflect_node_appends_event() -> None:
    node = _make_node(ReflectionVerdict(
        judgment="stuck",
        reasoning="连续失败",
        suggested_action="inject_hint",
        hint_message="换个工具",
    ))
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    update = await node(_state(msgs))
    events = update["reflection_events"]
    assert len(events) == 1
    ev = events[0]
    assert ev["judgment"] == "stuck"
    assert ev["suggested_action"] == "inject_hint"
    assert ev["hint_message"] == "换个工具"
    assert ev["triggered_by"] == "consecutive_tool_failures"


async def test_reflect_node_inject_hint_appends_system_message() -> None:
    node = _make_node(ReflectionVerdict(
        judgment="stuck",
        reasoning="x",
        suggested_action="inject_hint",
        hint_message="请改用 glob_search",
    ))
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    update = await node(_state(msgs))
    new_msgs = update["messages"]
    assert len(new_msgs) == 1
    sm = new_msgs[0]
    assert isinstance(sm, SystemMessage)
    assert sm.content == "请改用 glob_search"
    assert sm.additional_kwargs.get("source") == "reflection"


async def test_reflect_node_force_finish_appends_ai_message_no_tool_calls() -> None:
    node = _make_node(ReflectionVerdict(
        judgment="should_finish",
        reasoning="任务已经做完了",
        suggested_action="force_finish",
        hint_message="基于现有信息已能给出答案",
    ))
    # 用临近 recursion limit 触发，让 should_reflect 重跑能拿到 rule
    msgs = [HumanMessage(content="x")] + [
        AIMessage(content=f"step{i}", tool_calls=[]) for i in range(20)
    ]
    update = await node(_state(msgs))
    new_msgs = update["messages"]
    assert len(new_msgs) == 1
    am = new_msgs[0]
    assert isinstance(am, AIMessage)
    assert not am.tool_calls
    assert am.content == "基于现有信息已能给出答案"
    assert am.additional_kwargs.get("source") == "reflection-finish"


async def test_reflect_node_inject_hint_without_hint_message_falls_back() -> None:
    """模型说要 inject_hint 但没给 hint_message：仍写一条占位 SystemMessage，
    避免 reflection 静默失踪。"""
    node = _make_node(ReflectionVerdict(
        judgment="stuck",
        reasoning="x",
        suggested_action="inject_hint",
        hint_message=None,
    ))
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    update = await node(_state(msgs))
    new_msgs = update["messages"]
    assert len(new_msgs) == 1
    sm = new_msgs[0]
    assert isinstance(sm, SystemMessage)
    assert sm.content == "[reflection: 建议调整但未提供 hint]"
    assert sm.additional_kwargs.get("source") == "reflection"


async def test_reflect_node_continue_does_not_touch_messages() -> None:
    node = _make_node(ReflectionVerdict(
        judgment="on_track",
        reasoning="还能继续",
        suggested_action="continue",
    ))
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    update = await node(_state(msgs))
    # continue 分支：不应包含 messages 键
    assert "messages" not in update


async def test_reflect_node_event_carries_triggered_by() -> None:
    """模拟末尾 AI 无 tool_calls + 近期失败，期望 triggered_by 是
    finishing_after_recent_failures。"""
    node = _make_node(ReflectionVerdict(
        judgment="should_finish",
        reasoning="x",
        suggested_action="continue",
    ))
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "y"}, "2"),
        ToolMessage(content="ok", tool_call_id="2", name="read_file"),
        AIMessage(content="提前总结", tool_calls=[]),
    ]
    update = await node(_state(msgs))
    ev = update["reflection_events"][0]
    assert ev["triggered_by"] == "finishing_after_recent_failures"
