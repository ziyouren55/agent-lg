"""Reflect 节点工厂。

make_reflect_node(client) -> async callable(state) -> update dict

reflect_node 是纯函数：
- 输入 state
- 调 client.call_structured(schema=ReflectionVerdict, ...) 拿 StructuredResult
- 输出 state update dict（含 reflection_count、reflection_events、可选 transcript）

不做 console.print / logger.info / 任何副作用。"被观察"诉求由调用方读
state["reflection_events"]。
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from agent_lg.graphs.reflection import policy
from agent_lg.graphs.reflection.schema import ReflectionEvent, ReflectionVerdict
from agent_lg.llm.client import LLMClient
from agent_lg.transcript import AssistantText, StepFinish, derive_for_reflect

ReflectNode = Callable[[dict], Awaitable[dict[str, Any]]]


def make_reflect_node(client: LLMClient) -> ReflectNode:
    """工厂式构造 reflect 节点，闭包持有 LLMClient。

    structured output 细节（method=function_calling, stream=False, include_raw=True）、
    provider 协议合法化（prepare_messages）全交给 client.call_structured。
    本节点只关心：派生 messages → 调 client → 据 verdict 写 state update。

    reflect 节点旧行为"无 system prompt"保留：调用方传 system=""，
    DefaultLLMClient.call_structured 在 system 为空时跳过 SystemMessage 前置。
    详见 mydocs/plans/2026-06-02-llm-layer-refactor-pr2-plan.md。
    """

    async def reflect_node(state: dict) -> dict[str, Any]:
        messages = derive_for_reflect(state["transcript"])
        result = await client.call_structured(
            schema=ReflectionVerdict,
            system="",  # reflect 节点旧行为：无 system prompt
            messages=messages,
        )
        verdict = result.parsed
        # 重跑 should_reflect 拿 triggered_by。这是小冗余，换 router 的纯洁。
        _, rule = policy.should_reflect(state)

        if verdict is None:
            # 解析失败兜底：写一条记录失败原因的 reflection_event，judgment
            # 标 "on_track"、action "continue"，等同于"reflect 静默失效本轮"。
            # reasoning 里塞 parsing_error 和 raw 摘要方便 debug 模式定位。
            raw_summary = _summarize_raw(result.raw)
            event: ReflectionEvent = {
                "judgment": "on_track",
                "reasoning": (
                    f"reflection 解析失败，已降级 continue。"
                    f"parsing_error={result.parsing_error!r}; raw={raw_summary}"
                ),
                "suggested_action": "continue",
                "hint_message": None,
                "triggered_by": rule or "unknown",
            }
            return {
                "reflection_count": state["reflection_count"] + 1,
                "reflection_events": [event],
            }

        event = {
            "judgment": verdict.judgment,
            "reasoning": verdict.reasoning,
            "suggested_action": verdict.suggested_action,
            "hint_message": verdict.hint_message,
            "triggered_by": rule or "unknown",
        }

        update: dict[str, Any] = {
            "reflection_count": state["reflection_count"] + 1,
            "reflection_events": [event],
        }

        if verdict.suggested_action == "force_finish":
            content = verdict.hint_message or "[reflection: 强制收尾]"
            # transcript-only：写 AssistantText + StepFinish 表达"reflect 综合现有
            # 信息合成的 final 答案、当前 step 正常完结"。reason 用 "normal"，
            # 不是 interrupted / recursion_limit（那两类是 runtime 兜底场景）。
            update["transcript"] = [
                AssistantText(content=content),
                StepFinish(reason="normal"),
            ]
        # continue：不动 transcript，下一轮 LLM 重新决策。
        # inject_hint 已在 schema 层移除——历史 LLM 输出会被 pydantic 拒，
        # include_raw 兜底降级成 continue verdict。

        return update

    return reflect_node


def _summarize_raw(raw: Any, max_chars: int = 200) -> str:
    """从 StructuredResult.raw 里抽 raw response 摘要给 reasoning 用。

    raw 通常是 AIMessage，content 可能很长，截断到 max_chars 防 reasoning 爆。
    解析不出来时返回 repr 兜底，永不抛。
    """
    if raw is None:
        return "None"
    content = getattr(raw, "content", None)
    if content is None:
        return repr(raw)[:max_chars]
    s = str(content)
    return s if len(s) <= max_chars else s[: max_chars - 3] + "..."
