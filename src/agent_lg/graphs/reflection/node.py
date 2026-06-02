"""Reflect 节点工厂。

make_reflect_node(reflect_llm) -> async callable(state) -> update dict

reflect_node 是纯函数：
- 输入 state
- 调 reflect_llm.with_structured_output(ReflectionVerdict).ainvoke(messages)
- 输出 state update dict（含 reflection_count、reflection_events、可选 transcript）

不做 console.print / logger.info / 任何副作用。"被观察"诉求由调用方读
state["reflection_events"]。
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from langchain_core.language_models import BaseChatModel

from agent_lg.graphs.reflection import policy
from agent_lg.graphs.reflection.schema import ReflectionEvent, ReflectionVerdict
from agent_lg.llm.compat import prepare_messages
from agent_lg.transcript import AssistantText, StepFinish, derive_for_reflect

ReflectNode = Callable[[dict], Awaitable[dict[str, Any]]]


def make_reflect_node(reflect_llm: BaseChatModel, *, provider: str) -> ReflectNode:
    """工厂式构造 reflect 节点，闭包持有 reflect_llm 的 structured 形态。

    provider 透传给 prepare_messages，用于在投递给 LLM 前做 provider-aware
    协议合法化（如 Anthropic 的 user-side 终止）。

    method="function_calling"：默认 json_schema 路径在 OpenAI 兼容网关
    （把 OpenAI 协议翻译成 Anthropic）下经常不被支持，导致 SDK 累积 chunk
    时 from_json("") 抛 ValueError。改走 function_calling（tool-use 协议）
    在 OpenAI / Anthropic 网关都是事实标准。
    stream=False：防网关在 streaming 模式下中间 chunk 解析空 JSON。reflect
    单次调用，不需要流式。
    include_raw=True：兜底 reflect LLM 输出偏离 ReflectionVerdict schema 的
    情况——主 ReAct 的 history 里满是 task_write/run_shell 等 tool_calls,
    LLM 看完容易"模仿历史"输出 task_write 而非 ReflectionVerdict（解析时抛
    OutputParserException），或干脆输出纯文本（解析得到 None）。include_raw
    让 langchain 把 raw/parsed/parsing_error 三件套打包返回，不抛异常。
    详见 mydocs/problems/2026-05-31-reflection-node-fragility.md。
    """
    structured = reflect_llm.with_structured_output(
        ReflectionVerdict,
        method="function_calling",
        include_raw=True,
    ).bind(stream=False)

    async def reflect_node(state: dict) -> dict[str, Any]:
        # derive_for_reflect 是纯投影（filter_compacted + parts_to_messages）；
        # Anthropic 协议合法化（孤儿 tool_calls + user-side 终止）由 prepare_messages
        # 显式负责。
        messages = derive_for_reflect(state["transcript"])
        prepared = prepare_messages(messages, provider=provider)
        result = await structured.ainvoke(prepared)
        verdict = result.get("parsed") if isinstance(result, dict) else None
        parsing_error = result.get("parsing_error") if isinstance(result, dict) else None
        # 重跑 should_reflect 拿 triggered_by。这是小冗余，换 router 的纯洁。
        _, rule = policy.should_reflect(state)

        if not isinstance(verdict, ReflectionVerdict):
            # 解析失败兜底：写一条记录失败原因的 reflection_event，judgment
            # 标 "on_track"、action "continue"，等同于"reflect 静默失效本轮"。
            # reasoning 里塞 parsing_error 和 raw 摘要方便 debug 模式定位。
            raw_summary = _summarize_raw(result)
            event: ReflectionEvent = {
                "judgment": "on_track",
                "reasoning": (
                    f"reflection 解析失败，已降级 continue。"
                    f"parsing_error={parsing_error!r}; raw={raw_summary}"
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


def _summarize_raw(result: Any, max_chars: int = 200) -> str:
    """从 include_raw 三件套里抽 raw response 摘要给 reasoning 用。

    raw 通常是 AIMessage，content 可能很长，截断到 max_chars 防 reasoning 爆。
    解析不出来时返回 repr 兜底，永不抛。
    """
    if not isinstance(result, dict):
        return repr(result)[:max_chars]
    raw = result.get("raw")
    if raw is None:
        return "None"
    content = getattr(raw, "content", None)
    if content is None:
        return repr(raw)[:max_chars]
    s = str(content)
    return s if len(s) <= max_chars else s[:max_chars - 3] + "..."
