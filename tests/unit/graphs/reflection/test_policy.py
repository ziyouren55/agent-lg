"""Reflection policy 5 条触发规则测试。

每条规则一个或多个独立 case。state 用最小 dict 形态构造（TypedDict 在
runtime 是 dict）。"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_lg.graphs.reflection.policy import (
    REFLECTION_HARD_LIMIT,
    NEAR_RECURSION_THRESHOLD,
    _last_task_write_snapshot,
    _tool_call_signature,
    should_reflect,
)


def _state(messages: list, reflection_count: int = 0) -> dict:
    """构造最小可用 state dict。"""
    return {
        "messages": messages,
        "reflection_count": reflection_count,
        "reflection_events": [],
    }


def _ai_no_tools(content: str = "done") -> AIMessage:
    return AIMessage(content=content, tool_calls=[])


def _ai_with_tool(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def _tool_error(content: str, tool_call_id: str, name: str = "read_file") -> ToolMessage:
    return ToolMessage(
        content=content, tool_call_id=tool_call_id, name=name, status="error"
    )


def _tool_ok(content: str, tool_call_id: str, name: str = "read_file") -> ToolMessage:
    return ToolMessage(content=content, tool_call_id=tool_call_id, name=name)


def test_should_reflect_blocks_when_count_reached_limit() -> None:
    """reflection_count >= REFLECTION_HARD_LIMIT 直接返回 False，不再触发。"""
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    triggered, rule = should_reflect(_state(msgs, reflection_count=REFLECTION_HARD_LIMIT))
    assert triggered is False
    assert rule is None


def test_consecutive_tool_failures_triggers() -> None:
    """末尾两条 ToolMessage 都是 error → 触发，规则名 consecutive_tool_failures。"""
    msgs = [
        HumanMessage(content="读 x"),
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    triggered, rule = should_reflect(_state(msgs))
    assert triggered is True
    assert rule == "consecutive_tool_failures"


def test_consecutive_tool_failures_requires_at_least_two() -> None:
    """只有一条失败 → 不触发该规则。"""
    msgs = [
        HumanMessage(content="读 x"),
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
    ]
    triggered, rule = should_reflect(_state(msgs))
    # 单条失败不触发 consecutive_tool_failures；其它规则也不应触发
    assert rule != "consecutive_tool_failures"


def test_repeated_tool_args_triggers_on_three_identical() -> None:
    """末尾三条 AIMessage 调同名同 args 工具 → 触发 repeated_tool_args。"""
    msgs = [
        HumanMessage(content="读 x"),
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_ok("ok", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_ok("ok", "2"),
        _ai_with_tool("read_file", {"path": "x"}, "3"),
        _tool_ok("ok", "3"),
    ]
    triggered, rule = should_reflect(_state(msgs))
    assert triggered is True
    assert rule == "repeated_tool_args"


def test_repeated_tool_args_ignores_different_args() -> None:
    """args 不同 → 不触发 repeated_tool_args。"""
    msgs = [
        _ai_with_tool("read_file", {"path": "a"}, "1"),
        _tool_ok("ok", "1"),
        _ai_with_tool("read_file", {"path": "b"}, "2"),
        _tool_ok("ok", "2"),
        _ai_with_tool("read_file", {"path": "c"}, "3"),
        _tool_ok("ok", "3"),
    ]
    triggered, rule = should_reflect(_state(msgs))
    assert rule != "repeated_tool_args"


def test_near_recursion_limit_triggers_at_threshold() -> None:
    """messages 长度 >= NEAR_RECURSION_THRESHOLD → 触发 near_recursion_limit。"""
    msgs = [HumanMessage(content="x")] + [_ai_no_tools(f"step{i}") for i in range(NEAR_RECURSION_THRESHOLD)]
    triggered, rule = should_reflect(_state(msgs))
    assert triggered is True
    assert rule == "near_recursion_limit"


def test_finishing_with_unfinished_tasks_triggers() -> None:
    """末尾 AIMessage 无 tool_calls + task_write 快照含 pending → 触发。"""
    msgs = [
        HumanMessage(content="多步任务"),
        _ai_with_tool(
            "task_write",
            {"tasks": [
                {"content": "a", "status": "completed"},
                {"content": "b", "status": "pending"},
            ]},
            "tw1",
        ),
        ToolMessage(content="📋 任务清单（共 2 项）", tool_call_id="tw1", name="task_write"),
        _ai_no_tools("我提前总结一下"),
    ]
    triggered, rule = should_reflect(_state(msgs))
    assert triggered is True
    assert rule == "finishing_with_unfinished_tasks"


def test_finishing_with_unfinished_tasks_skips_when_all_done() -> None:
    """全 completed → 不触发该规则。"""
    msgs = [
        _ai_with_tool(
            "task_write",
            {"tasks": [
                {"content": "a", "status": "completed"},
                {"content": "b", "status": "completed"},
            ]},
            "tw1",
        ),
        ToolMessage(content="...", tool_call_id="tw1", name="task_write"),
        _ai_no_tools("done"),
    ]
    triggered, rule = should_reflect(_state(msgs))
    assert rule != "finishing_with_unfinished_tasks"


def test_finishing_after_recent_failures_triggers() -> None:
    """末尾 AI 无 tool_calls + 最近 5 条含 error ToolMessage → 触发。"""
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "y"}, "2"),
        _tool_ok("contents", "2"),
        _ai_no_tools("没找到那个文件，但找到了相关的"),
    ]
    triggered, rule = should_reflect(_state(msgs))
    assert triggered is True
    assert rule == "finishing_after_recent_failures"


def test_tool_call_signature_stable_for_same_args() -> None:
    """字典 key 顺序无关：sort_keys=True 已保证。"""
    s1 = _tool_call_signature({"name": "x", "args": {"a": 1, "b": 2}})
    s2 = _tool_call_signature({"name": "x", "args": {"b": 2, "a": 1}})
    assert s1 == s2


def test_last_task_write_snapshot_returns_latest() -> None:
    """多次 task_write 取最近一次的 tasks。"""
    msgs = [
        _ai_with_tool(
            "task_write",
            {"tasks": [{"content": "old", "status": "pending"}]},
            "tw1",
        ),
        ToolMessage(content="...", tool_call_id="tw1", name="task_write"),
        _ai_with_tool(
            "task_write",
            {"tasks": [{"content": "new", "status": "in_progress"}]},
            "tw2",
        ),
        ToolMessage(content="...", tool_call_id="tw2", name="task_write"),
    ]
    snapshot = _last_task_write_snapshot(msgs)
    assert snapshot is not None
    assert snapshot[0]["content"] == "new"
