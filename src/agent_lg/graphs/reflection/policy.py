"""Reflection 触发规则。纯函数集合，无副作用。

调用入口 should_reflect(state) -> (bool, rule_name | None)。规则按以下顺序
判定，命中即返回（短路）：
1. consecutive_tool_failures —— 历史倒数 N 条 ToolMessage 全 error
2. repeated_tool_args —— 历史倒数 N 条 AIMessage(tool_calls) 同名同 args
3. near_recursion_limit —— messages 长度临近 LangGraph 默认 25 步上限

reflection_count >= REFLECTION_HARD_LIMIT 时直接返 False，防同轮死循环。

触发时机说明：
reflect 节点只在 route_after_agent 看到"末尾是无 tool_calls 的 AIMessage
（即 final 形态）"时才会被路由进入——graph 拓扑决定。带 tool_calls 的
AIMessage 会先被 route_after_agent 抢先送去 tools，policy 拿不到判断权。
所以 policy 实际是"final 时刻的 reviewer 触发器"：在 final 已经写出来
之后，根据历史病态（失败堆积、重复调用、步数过多）决定要不要把这条
final 交给 reflect LLM 再审一次。reflect 审完无论 verdict 如何都直接
END（不会回 call_llm）——continue 放行 final、force_finish 写新 AIMessage
覆盖之。

历史上还有过两条 _finishing_* 规则（"主 agent 给完 final 但 reflect 觉得
它不该给"），已移除。详见
mydocs/specs/2026-05-31-reflection-minimal-fix-design.md。
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

REFLECTION_HARD_LIMIT = 2  # 同轮 reflect 触发上限
NEAR_RECURSION_THRESHOLD = 20  # LangGraph 默认 25 步，留 5 步预算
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
    return False, None


def _consecutive_tool_failures(state: dict) -> bool:
    """历史倒数 N 条 ToolMessage 全是 error。"""
    msgs = state["messages"]
    tool_msgs = [m for m in reversed(msgs) if isinstance(m, ToolMessage)]
    if len(tool_msgs) < CONSECUTIVE_FAILURE_THRESHOLD:
        return False
    return all(_is_tool_error(m) for m in tool_msgs[:CONSECUTIVE_FAILURE_THRESHOLD])


def _repeated_tool_args(state: dict) -> bool:
    """历史倒数 N 条 AIMessage(tool_calls) 同名同 args。"""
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


def _is_tool_error(msg: ToolMessage) -> bool:
    """判定 ToolMessage 是不是失败。LangGraph ToolNode 失败时 status='error'。"""
    return getattr(msg, "status", None) == "error"


def _tool_call_signature(tc: dict[str, Any]) -> str:
    """把 tool_call 序列化成可比签名。dict key 顺序无关。"""
    name = tc.get("name", "")
    args = tc.get("args", {})
    return f"{name}::{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
