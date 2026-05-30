"""Reflection 触发规则。纯函数集合，无副作用。

调用入口 should_reflect(state) -> (bool, rule_name | None)。规则按以下顺序
判定，命中即返回（短路）：
1. consecutive_tool_failures —— 末尾连续 N 条 ToolMessage 全 error
2. repeated_tool_args —— 末尾连续 N 条 AIMessage 调同名同 args 工具
3. near_recursion_limit —— messages 长度临近 LangGraph 默认 25 步上限
4. finishing_with_unfinished_tasks —— 准备 final 但 task_write 还有未完成项
5. finishing_after_recent_failures —— 准备 final 但最近有失败工具

reflection_count >= REFLECTION_HARD_LIMIT 时直接返 False，防同轮死循环。
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

REFLECTION_HARD_LIMIT = 2  # 同轮 reflect 触发上限
NEAR_RECURSION_THRESHOLD = 20  # LangGraph 默认 25 步，留 5 步预算
RECENT_FAILURE_LOOKBACK = 5
CONSECUTIVE_FAILURE_THRESHOLD = 2
REPEATED_ARGS_THRESHOLD = 3


def should_reflect(state: dict) -> tuple[bool, str | None]:
    """判定是否应该走 reflect 节点。

    返回 (是否触发, 触发规则名)。规则名给 ReflectionEvent.triggered_by 用。
    state 用 dict 而非 ReactState 类型注解，避免 policy / state 互相 import。
    """
    if state["reflection_count"] >= REFLECTION_HARD_LIMIT:
        return False, None

    if _consecutive_tool_failures(state):
        return True, "consecutive_tool_failures"
    if _repeated_tool_args(state):
        return True, "repeated_tool_args"
    if _near_recursion_limit(state):
        return True, "near_recursion_limit"
    if _finishing_with_unfinished_tasks(state):
        return True, "finishing_with_unfinished_tasks"
    if _finishing_after_recent_failures(state):
        return True, "finishing_after_recent_failures"
    return False, None


def _consecutive_tool_failures(state: dict) -> bool:
    """末尾连续 N 条 ToolMessage 全是失败。"""
    msgs = state["messages"]
    tool_msgs = [m for m in reversed(msgs) if isinstance(m, ToolMessage)]
    if len(tool_msgs) < CONSECUTIVE_FAILURE_THRESHOLD:
        return False
    return all(_is_tool_error(m) for m in tool_msgs[:CONSECUTIVE_FAILURE_THRESHOLD])


def _repeated_tool_args(state: dict) -> bool:
    """末尾连续 N 条 AIMessage 调同名同 args 工具。"""
    msgs = state["messages"]
    ai_with_calls = [
        m for m in reversed(msgs)
        if isinstance(m, AIMessage) and m.tool_calls
    ]
    if len(ai_with_calls) < REPEATED_ARGS_THRESHOLD:
        return False
    # 简化：只看每条 AIMessage 的首个 tool_call；并行调用暂不展开比对。
    sigs = [
        _tool_call_signature(m.tool_calls[0])
        for m in ai_with_calls[:REPEATED_ARGS_THRESHOLD]
    ]
    return len(set(sigs)) == 1


def _near_recursion_limit(state: dict) -> bool:
    """messages 长度作为 step 代理（每步至少加 1 条 AI/Tool message）。"""
    return len(state["messages"]) >= NEAR_RECURSION_THRESHOLD


def _finishing_with_unfinished_tasks(state: dict) -> bool:
    """LLM 准备 final（无 tool_calls）但 task_write 末次快照含 in_progress / pending。"""
    last = state["messages"][-1] if state["messages"] else None
    if not isinstance(last, AIMessage) or last.tool_calls:
        return False
    snapshot = _last_task_write_snapshot(state["messages"])
    if snapshot is None:
        return False
    return any(t.get("status") in ("in_progress", "pending") for t in snapshot)


def _finishing_after_recent_failures(state: dict) -> bool:
    """LLM 准备 final 但最近 LOOKBACK 条里有失败工具。"""
    last = state["messages"][-1] if state["messages"] else None
    if not isinstance(last, AIMessage) or last.tool_calls:
        return False
    recent = state["messages"][-RECENT_FAILURE_LOOKBACK:]
    return any(
        isinstance(m, ToolMessage) and _is_tool_error(m) for m in recent
    )


def _is_tool_error(msg: ToolMessage) -> bool:
    """判定 ToolMessage 是不是失败。LangGraph ToolNode 失败时 status='error'。"""
    return getattr(msg, "status", None) == "error"


def _tool_call_signature(tc: dict[str, Any]) -> str:
    """把 tool_call 序列化成可比签名。dict key 顺序无关。"""
    name = tc.get("name", "")
    args = tc.get("args", {})
    return f"{name}::{json.dumps(args, sort_keys=True, ensure_ascii=False)}"


def _last_task_write_snapshot(messages: list) -> list[dict] | None:
    """从 messages 末尾向前找最近一次 task_write 的 ToolMessage，反推 tasks。

    task_write ToolMessage.content 是渲染文本，不是结构化数据。要拿原始
    tasks 列表，得找它前一条 AIMessage.tool_calls 里 task_write 调用的 args。
    """
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, ToolMessage) and getattr(m, "name", None) == "task_write":
            for j in range(i - 1, -1, -1):
                prev = messages[j]
                if isinstance(prev, AIMessage) and prev.tool_calls:
                    for tc in prev.tool_calls:
                        if tc.get("name") == "task_write":
                            return tc.get("args", {}).get("tasks", [])
            return None
    return None
