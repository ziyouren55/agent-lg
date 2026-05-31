"""Reflection 触发规则。纯函数集合，无副作用。

调用入口 should_reflect(state) -> (bool, rule_name | None)。规则按以下顺序
判定，命中即返回（短路）：
1. consecutive_tool_failures —— 历史倒数 N 条 ToolResult 全 status="error"
2. repeated_tool_args —— 历史倒数 N 条 ToolCall 同名同 args

reflection_count >= REFLECTION_HARD_LIMIT 时直接返 False，防同轮死循环。

触发时机说明：
reflect 节点只在 route_after_agent 看到"末尾是无 tool_calls 的 AIMessage
（即 final 形态）"时才会被路由进入——graph 拓扑决定。带 tool_calls 的
AIMessage 会先被 route_after_agent 抢先送去 tools，policy 拿不到判断权。
所以 policy 实际是"final 时刻的 reviewer 触发器"：在 final 已经写出来
之后，根据历史病态（失败堆积、重复调用）决定要不要把这条 final 交给
reflect LLM 再审一次。reflect 审完无论 verdict 如何都直接 END
（不会回 call_llm）——continue 放行 final、force_finish 写新 AIMessage 覆盖之。

历史上还有过两条 _finishing_* 规则（"主 agent 给完 final 但 reflect 觉得
它不该给"），已移除。详见
mydocs/specs/2026-05-31-reflection-minimal-fix-design.md。

2026-05-31 又删了 near_recursion_limit 规则：recursion_limit 抬到 100 后,
"step ≥ 20 触发"的阈值无意义；且"临近递归上限"是 runtime 层职责
（GraphRecursionError 兜底已处理），不该让 reflect 当兜底。
详见 mydocs/specs/2026-05-31-prune-context-design.md。

Step 8.1（2026-06-01）：规则改读 state["transcript"]（Part 序列），不再读
state["messages"]。failures 看 ToolResult.status=="error"；repeated 看
ToolCall.tool_name + .args。语义偏移：旧实现按 AIMessage 切片 + 每条 AIMessage
只比 tool_calls[0]；新实现按 ToolCall Part 切片，"最近 N 条 ToolCall（不分批）"
更贴近规则本意——并行多 tool_calls 时不再被静默忽略。
"""

from __future__ import annotations

import json

from agent_lg.transcript import ToolCall, ToolResult

REFLECTION_HARD_LIMIT = 2  # 同轮 reflect 触发上限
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
    return False, None


def _consecutive_tool_failures(state: dict) -> bool:
    """历史倒数 N 条 ToolResult 全是 error。"""
    transcript = state["transcript"]
    tool_results = [p for p in reversed(transcript) if isinstance(p, ToolResult)]
    if len(tool_results) < CONSECUTIVE_FAILURE_THRESHOLD:
        return False
    return all(
        p.status == "error" for p in tool_results[:CONSECUTIVE_FAILURE_THRESHOLD]
    )


def _repeated_tool_args(state: dict) -> bool:
    """历史倒数 N 条 ToolCall 同名同 args。

    Part 化后每个 ToolCall 是一个独立 Part，并行调用展开为多条；这里"最近 N
    条 ToolCall"不分批次——即同一 AIMessage 发的多 tool_calls 也参与比对。
    相比旧实现（按 AIMessage 切片 + 只比 tool_calls[0]），更贴近规则本意：
    若 agent 反复打同一组并行调用，新实现会触发；若并行调用之间 args 不同，
    则签名不一致、不触发。
    """
    transcript = state["transcript"]
    tool_calls = [p for p in reversed(transcript) if isinstance(p, ToolCall)]
    if len(tool_calls) < REPEATED_ARGS_THRESHOLD:
        return False
    sigs = [_tool_call_signature(tc) for tc in tool_calls[:REPEATED_ARGS_THRESHOLD]]
    return len(set(sigs)) == 1


def _tool_call_signature(tc: ToolCall) -> str:
    """把 ToolCall Part 序列化成可比签名。dict key 顺序无关。"""
    args_canon = json.dumps(tc.args, sort_keys=True, ensure_ascii=False)
    return f"{tc.tool_name}::{args_canon}"
