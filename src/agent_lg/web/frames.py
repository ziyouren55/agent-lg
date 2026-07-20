"""SSE 语义帧协议——帧的单一定义（spec §2.1，Q10 全集）。

后端把 astream_events dict 翻译成这些帧（见 web/sse.py），前端按 type
判别渲染。约束：帧必须 JSON 可序列化，绝不含 LangChain 对象。

每帧公共头：type（判别键）+ session_id + seq（单调递增，二版回放/去重用，
一版也带，接口预留）。
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field


class _FrameBase(BaseModel):
    """所有帧的公共头。子类各自声明 type 字面量作判别键。"""

    session_id: str
    seq: int


class ThinkingFrame(_FrameBase):
    type: Literal["thinking"] = "thinking"
    text: str | None = None
    n_chars: int = 0


class ToolCallFrame(_FrameBase):
    type: Literal["tool_call"] = "tool_call"
    tool_call_id: str
    name: str
    summary: str


class AnswerDeltaFrame(_FrameBase):
    type: Literal["answer_delta"] = "answer_delta"
    text: str


class AnswerEndFrame(_FrameBase):
    type: Literal["answer_end"] = "answer_end"
    markdown: str


class ToolResultFrame(_FrameBase):
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str
    content: str
    status: str


class CompactFrame(_FrameBase):
    type: Literal["compact"] = "compact"
    tokens_before: int
    tokens_after: int
    noop: bool
    breaker_tripped: bool


class SubagentFrame(_FrameBase):
    type: Literal["subagent"] = "subagent"
    phase: str
    agent_name: str
    task_id: str
    parent_tool_call_id: str | None = None
    steps: int | None = None
    tool_calls: int | None = None
    duration: float | None = None
    tool_name: str | None = None


class ExtensionGrantedFrame(_FrameBase):
    type: Literal["extension_granted"] = "extension_granted"
    grant_no: int
    grants_total: int
    new_limit: int
    step: int
    hard_ceiling: int


class RecursionLimitFrame(_FrameBase):
    type: Literal["recursion_limit"] = "recursion_limit"
    content: str
    reason: str
    step: int


class UserFrame(_FrameBase):
    """历史回放专用帧：用户消息。实时流后端不产此帧（用户消息由前端 echo）。"""

    type: Literal["user"] = "user"
    text: str


class CancelledFrame(_FrameBase):
    type: Literal["cancelled"] = "cancelled"
    reason: str


class PermissionAskedFrame(_FrameBase):
    """危险工具挂起等审批(内核 permission_asked custom event 的帧形态)。

    request_id 全局唯一(gate 用 uuid4().hex[:8]);前端裁决走
    POST /api/permission/{request_id} 回填。options 是允许的裁决集。
    """

    type: Literal["permission_asked"] = "permission_asked"
    request_id: str
    tool_name: str
    args_summary: str
    reason: str
    options: list[str]


class DoneFrame(_FrameBase):
    type: Literal["done"] = "done"


class ErrorFrame(_FrameBase):
    type: Literal["error"] = "error"
    error_type: str
    message: str


# 判别联合：前端/测试用 TypeAdapter(Frame) 按 type 解回正确子类。
Frame = Annotated[
    Union[
        ThinkingFrame,
        ToolCallFrame,
        AnswerDeltaFrame,
        AnswerEndFrame,
        ToolResultFrame,
        CompactFrame,
        SubagentFrame,
        ExtensionGrantedFrame,
        RecursionLimitFrame,
        CancelledFrame,
        PermissionAskedFrame,
        DoneFrame,
        ErrorFrame,
        UserFrame,
    ],
    Field(discriminator="type"),
]
