"""Reflect 节点工厂。

make_reflect_node(reflect_llm) -> async callable(state) -> update dict

reflect_node 是纯函数：
- 输入 state
- 调 reflect_llm.with_structured_output(ReflectionVerdict).ainvoke(messages)
- 输出 state update dict（含 reflection_count、reflection_events、可选 messages）

不做 console.print / logger.info / 任何副作用。"被观察"诉求由调用方读
state["reflection_events"]。
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent_lg.graphs.reflection import policy
from agent_lg.graphs.reflection.schema import ReflectionEvent, ReflectionVerdict

ReflectNode = Callable[[dict], Awaitable[dict[str, Any]]]

# 兼容 Anthropic 协议（要求 conversation 必须以 user 结尾）。
# OpenAI 协议宽松不要求；追加这条 prompt 在两种 provider 下都安全，
# 且让 reflect 想让 LLM 干嘛更显式。
_REFLECT_PROMPT = (
    "请基于以上对话给出 reflection 判断：agent 的进展是 on_track 还是 stuck，"
    "并按 ReflectionVerdict schema 返回结构化结果。"
)


def make_reflect_node(reflect_llm: BaseChatModel) -> ReflectNode:
    """工厂式构造 reflect 节点，闭包持有 reflect_llm 的 structured 形态。

    method="function_calling"：默认 json_schema 路径在 OpenAI 兼容网关
    （把 OpenAI 协议翻译成 Anthropic）下经常不被支持，导致 SDK 累积 chunk
    时 from_json("") 抛 ValueError。改走 function_calling（tool-use 协议）
    在 OpenAI / Anthropic 网关都是事实标准。
    stream=False：防网关在 streaming 模式下中间 chunk 解析空 JSON。reflect
    单次调用，不需要流式。
    """
    structured = reflect_llm.with_structured_output(
        ReflectionVerdict,
        method="function_calling",
    ).bind(stream=False)

    async def reflect_node(state: dict) -> dict[str, Any]:
        messages = list(state["messages"]) + [HumanMessage(content=_REFLECT_PROMPT)]
        verdict: ReflectionVerdict = await structured.ainvoke(messages)
        # 重跑 should_reflect 拿 triggered_by。这是小冗余，换 router 的纯洁。
        _, rule = policy.should_reflect(state)

        event: ReflectionEvent = {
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

        if verdict.suggested_action == "inject_hint":
            # 模型说要 inject 但没给 hint：仍写一条占位提示，避免 reflection 静默失踪
            update["messages"] = [SystemMessage(
                content=verdict.hint_message or "[reflection: 建议调整但未提供 hint]",
                additional_kwargs={"source": "reflection"},
            )]
        elif verdict.suggested_action == "force_finish":
            update["messages"] = [AIMessage(
                content=verdict.hint_message or "[reflection: 强制收尾]",
                additional_kwargs={"source": "reflection-finish"},
            )]
        # continue：不动 messages，下一轮 LLM 重新决策

        return update

    return reflect_node
