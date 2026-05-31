"""Reflection policy 触发规则测试。

每条规则一个或多个独立 case。state 用最小 dict 形态构造（TypedDict 在
runtime 是 dict）。"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_lg.graphs.reflection.policy import (
    REFLECTION_HARD_LIMIT,
    _tool_call_signature,
    should_reflect,
)


def _state(messages: list, reflection_count: int = 0) -> dict:
    """构造最小可用 state dict。"""
    return {
        "messages": messages,
        "reflection_count": reflection_count,
        "reflection_events": [],
        "prune_events": [],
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
    """末尾两条 ToolMessage 都是 error → 触发。"""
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
    """只有一条失败 → 不触发任何规则。"""
    msgs = [
        HumanMessage(content="读 x"),
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
    ]
    triggered, rule = should_reflect(_state(msgs))
    assert triggered is False
    assert rule is None


def test_repeated_tool_args_triggers_on_three_identical() -> None:
    """末尾三条 AIMessage 调同名同 args → 触发 repeated_tool_args。"""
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
    """args 不同 → 不触发任何规则。"""
    msgs = [
        _ai_with_tool("read_file", {"path": "a"}, "1"),
        _tool_ok("ok", "1"),
        _ai_with_tool("read_file", {"path": "b"}, "2"),
        _tool_ok("ok", "2"),
        _ai_with_tool("read_file", {"path": "c"}, "3"),
        _tool_ok("ok", "3"),
    ]
    triggered, rule = should_reflect(_state(msgs))
    assert triggered is False
    assert rule is None


def test_high_step_count_no_longer_triggers() -> None:
    """messages 长度 ≥ 旧 NEAR_RECURSION_THRESHOLD（20）且无失败堆积、无重复
    args → 不再触发。规则已移除，"临近递归上限" 由 runtime 层接
    GraphRecursionError 兜底，详见 mydocs/specs/2026-05-31-prune-context-design.md。"""
    msgs: list = [HumanMessage(content="x")] + [_ai_no_tools(f"step{i}") for i in range(50)]
    triggered, rule = should_reflect(_state(msgs))
    assert triggered is False
    assert rule is None


def test_finishing_aimessage_with_recent_failures_does_not_trigger() -> None:
    """末尾是无 tool_calls 的 final AIMessage + 最近有失败工具：本来会被
    _finishing_after_recent_failures 抓回 reflect。规则砍掉后，final answer
    不再被拉回 reflect → call_llm，避免 ensure_user_terminal 追加伪
    HumanMessage 让 LLM 以为用户要继续。"""
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "y"}, "2"),
        _tool_ok("contents", "2"),
        _ai_no_tools("没找到那个文件，但找到了相关的"),
    ]
    triggered, rule = should_reflect(_state(msgs))
    assert triggered is False
    assert rule is None


def test_finishing_aimessage_with_pending_tasks_does_not_trigger() -> None:
    """末尾 final AIMessage + task_write 快照含 pending：本来会被
    _finishing_with_unfinished_tasks 抓走，砍后不触发。"""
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
    assert triggered is False
    assert rule is None


def test_tool_call_signature_stable_for_same_args() -> None:
    """字典 key 顺序无关：sort_keys=True 已保证。"""
    s1 = _tool_call_signature({"name": "x", "args": {"a": 1, "b": 2}})
    s2 = _tool_call_signature({"name": "x", "args": {"b": 2, "a": 1}})
    assert s1 == s2
