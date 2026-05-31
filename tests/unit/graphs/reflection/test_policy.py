"""Reflection policy 触发规则测试。

每条规则一个或多个独立 case。state 用最小 dict 形态构造（TypedDict 在
runtime 是 dict）。Step 8.1 起：规则读 transcript（Part 序列），不再读
messages。fixture 直接构造 transcript Parts。
"""

from __future__ import annotations

from agent_lg.graphs.reflection.policy import (
    REFLECTION_HARD_LIMIT,
    _tool_call_signature,
    should_reflect,
)
from agent_lg.transcript import (
    AssistantText,
    Part,
    ToolCall,
    ToolResult,
    UserText,
)


def _state(transcript: list[Part], reflection_count: int = 0) -> dict:
    """构造最小可用 state dict。"""
    return {
        "messages": [],
        "transcript": transcript,
        "reflection_count": reflection_count,
        "reflection_events": [],
        "prune_events": [],
    }


def _tool_call(name: str, args: dict, call_id: str) -> ToolCall:
    return ToolCall(tool_call_id=call_id, tool_name=name, args=args)


def _tool_error(content: str, call_id: str, name: str = "read_file") -> ToolResult:
    return ToolResult(
        tool_call_id=call_id, tool_name=name, content=content, status="error"
    )


def _tool_ok(content: str, call_id: str, name: str = "read_file") -> ToolResult:
    return ToolResult(
        tool_call_id=call_id, tool_name=name, content=content, status="ok"
    )


def test_should_reflect_blocks_when_count_reached_limit() -> None:
    """reflection_count >= REFLECTION_HARD_LIMIT 直接返回 False，不再触发。"""
    transcript: list[Part] = [
        _tool_call("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _tool_call("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    triggered, rule = should_reflect(
        _state(transcript, reflection_count=REFLECTION_HARD_LIMIT)
    )
    assert triggered is False
    assert rule is None


def test_consecutive_tool_failures_triggers() -> None:
    """末尾两条 ToolResult 都是 error → 触发。"""
    transcript: list[Part] = [
        UserText(content="读 x"),
        _tool_call("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _tool_call("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    triggered, rule = should_reflect(_state(transcript))
    assert triggered is True
    assert rule == "consecutive_tool_failures"


def test_consecutive_tool_failures_requires_at_least_two() -> None:
    """只有一条失败 → 不触发任何规则。"""
    transcript: list[Part] = [
        UserText(content="读 x"),
        _tool_call("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
    ]
    triggered, rule = should_reflect(_state(transcript))
    assert triggered is False
    assert rule is None


def test_repeated_tool_args_triggers_on_three_identical() -> None:
    """末尾三条 ToolCall 同名同 args → 触发 repeated_tool_args。"""
    transcript: list[Part] = [
        UserText(content="读 x"),
        _tool_call("read_file", {"path": "x"}, "1"),
        _tool_ok("ok", "1"),
        _tool_call("read_file", {"path": "x"}, "2"),
        _tool_ok("ok", "2"),
        _tool_call("read_file", {"path": "x"}, "3"),
        _tool_ok("ok", "3"),
    ]
    triggered, rule = should_reflect(_state(transcript))
    assert triggered is True
    assert rule == "repeated_tool_args"


def test_repeated_tool_args_ignores_different_args() -> None:
    """args 不同 → 不触发任何规则。"""
    transcript: list[Part] = [
        _tool_call("read_file", {"path": "a"}, "1"),
        _tool_ok("ok", "1"),
        _tool_call("read_file", {"path": "b"}, "2"),
        _tool_ok("ok", "2"),
        _tool_call("read_file", {"path": "c"}, "3"),
        _tool_ok("ok", "3"),
    ]
    triggered, rule = should_reflect(_state(transcript))
    assert triggered is False
    assert rule is None


def test_high_step_count_no_longer_triggers() -> None:
    """transcript 很长但无失败堆积、无重复 args → 不再触发。
    "临近递归上限" 由 runtime 层接 GraphRecursionError 兜底，
    详见 mydocs/specs/2026-05-31-prune-context-design.md。
    """
    transcript: list[Part] = [UserText(content="x")] + [
        AssistantText(content=f"step{i}") for i in range(50)
    ]
    triggered, rule = should_reflect(_state(transcript))
    assert triggered is False
    assert rule is None


def test_finishing_assistant_with_recent_failures_does_not_trigger() -> None:
    """末尾是 AssistantText（final answer）+ 最近有失败 ToolResult：本来会被
    _finishing_after_recent_failures 抓回 reflect。规则砍掉后不触发。"""
    transcript: list[Part] = [
        _tool_call("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _tool_call("read_file", {"path": "y"}, "2"),
        _tool_ok("contents", "2"),
        AssistantText(content="没找到那个文件，但找到了相关的"),
    ]
    triggered, rule = should_reflect(_state(transcript))
    assert triggered is False
    assert rule is None


def test_finishing_assistant_with_pending_tasks_does_not_trigger() -> None:
    """末尾 AssistantText + task_write 历史含 pending：原 _finishing_with_unfinished_tasks
    抓走，砍后不触发。"""
    transcript: list[Part] = [
        UserText(content="多步任务"),
        _tool_call(
            "task_write",
            {"tasks": [
                {"content": "a", "status": "completed"},
                {"content": "b", "status": "pending"},
            ]},
            "tw1",
        ),
        ToolResult(
            tool_call_id="tw1",
            tool_name="task_write",
            content="📋 任务清单（共 2 项）",
            status="ok",
        ),
        AssistantText(content="我提前总结一下"),
    ]
    triggered, rule = should_reflect(_state(transcript))
    assert triggered is False
    assert rule is None


def test_tool_call_signature_stable_for_same_args() -> None:
    """字典 key 顺序无关：sort_keys=True 已保证。"""
    s1 = _tool_call_signature(
        ToolCall(tool_call_id="a", tool_name="x", args={"a": 1, "b": 2})
    )
    s2 = _tool_call_signature(
        ToolCall(tool_call_id="b", tool_name="x", args={"b": 2, "a": 1})
    )
    assert s1 == s2


def test_tool_call_signature_distinguishes_name() -> None:
    """同 args 但工具名不同 → 签名不同。"""
    s1 = _tool_call_signature(
        ToolCall(tool_call_id="a", tool_name="x", args={"k": 1})
    )
    s2 = _tool_call_signature(
        ToolCall(tool_call_id="b", tool_name="y", args={"k": 1})
    )
    assert s1 != s2


# ---------------------------------------------------------------------------
# Semantic shift in _repeated_tool_args (Step 8.1)
# ---------------------------------------------------------------------------
# 旧实现按 AIMessage 切片 + 每 AIMessage 只比 tool_calls[0]；新实现按 ToolCall
# Part 切片，等价于"看最近 N 条 ToolCall（不分批次）"。下面两条 case 钉死该
# 行为。


def test_repeated_tool_args_triggers_with_parallel_calls_same_signature() -> None:
    """3 条独立 ToolCall（每条一个）连续同 args → 触发。
    （旧实现也会触发——AIMessage 切片下每个 AIMessage 一个 tool_call。）"""
    transcript: list[Part] = [
        UserText(content="x"),
        _tool_call("read_file", {"path": "x"}, "1"),
        _tool_ok("ok", "1"),
        _tool_call("read_file", {"path": "x"}, "2"),
        _tool_ok("ok", "2"),
        _tool_call("read_file", {"path": "x"}, "3"),
        _tool_ok("ok", "3"),
    ]
    triggered, rule = should_reflect(_state(transcript))
    assert triggered is True
    assert rule == "repeated_tool_args"


def test_repeated_tool_args_does_not_trigger_when_recent_calls_differ() -> None:
    """末尾 3 条 ToolCall 中有不同 args → 不触发。新实现"看最近 N 条 ToolCall
    无分批"语义下，并行调用（同 AIMessage 多 tool_calls）若 args 不同会拉低
    signature 重复度，不触发——这是相对旧实现的细微语义偏移，更贴近规则本意。
    """
    # 模拟一个 AIMessage 同时发 2 条不同 args 的 ToolCall，连续 3 个 step
    transcript: list[Part] = [
        UserText(content="x"),
        # step 1
        _tool_call("read_file", {"path": "a"}, "1a"),
        _tool_call("read_file", {"path": "b"}, "1b"),
        _tool_ok("ok", "1a"),
        _tool_ok("ok", "1b"),
        # step 2
        _tool_call("read_file", {"path": "a"}, "2a"),
        _tool_call("read_file", {"path": "b"}, "2b"),
        _tool_ok("ok", "2a"),
        _tool_ok("ok", "2b"),
        # step 3
        _tool_call("read_file", {"path": "a"}, "3a"),
        _tool_call("read_file", {"path": "b"}, "3b"),
        _tool_ok("ok", "3a"),
        _tool_ok("ok", "3b"),
    ]
    # 末尾 3 条 ToolCall 是 [3b("path":"b"), 3a("path":"a"), 2b("path":"b")]
    # （倒序后再取前 3）—— 不全一致，不触发。
    triggered, rule = should_reflect(_state(transcript))
    assert triggered is False
    assert rule is None
