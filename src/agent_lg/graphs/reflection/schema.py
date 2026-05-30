"""Reflection 节点的结构化输出与状态事件。

ReflectionVerdict:
    LLM reflect 节点 with_structured_output 的目标 schema。Pydantic v2，
    OpenAI tool calling 协议要求结构化 schema，必须 Pydantic。

ReflectionEvent:
    reflect 节点写入 state["reflection_events"] 的事件载体。TypedDict，
    跟 LangGraph state 风格一致；给渲染层 / 日志 / checkpoint replay 用。
"""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field


class ReflectionVerdict(BaseModel):
    """LLM 对当前 ReAct 进展的结构化判断。"""

    judgment: Literal["on_track", "stuck", "drifted", "should_finish"] = Field(
        description=(
            "对当前进展的判断：on_track 健康推进 / stuck 卡住 / "
            "drifted 偏题 / should_finish 该收尾了"
        )
    )
    reasoning: str = Field(description="判断的理由，给人看（--debug 渲染）")
    suggested_action: Literal["continue", "inject_hint", "force_finish"] = Field(
        description=(
            "建议动作：continue 不干预 / inject_hint 注入提示后续跑 / "
            "force_finish 强制收尾"
        )
    )
    hint_message: str | None = Field(
        default=None,
        description=(
            "suggested_action=inject_hint 时塞进 SystemMessage 的内容；"
            "force_finish 时作为收尾解释（可空）"
        ),
    )


class ReflectionEvent(TypedDict):
    """reflect 节点写入 state 的事件。"""

    judgment: str
    reasoning: str
    suggested_action: str
    hint_message: str | None
    triggered_by: str  # policy 层判定本次是哪条规则触发的
