from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class _PartBase(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class UserText(_PartBase):
    type: Literal["user_text"] = "user_text"
    content: str


class AssistantText(_PartBase):
    type: Literal["assistant_text"] = "assistant_text"
    content: str


class ToolCall(_PartBase):
    type: Literal["tool_call"] = "tool_call"
    tool_call_id: str
    tool_name: str
    args: dict[str, Any]


class ToolResult(_PartBase):
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    tool_name: str
    content: str
    status: Literal["ok", "error", "cancelled"] = "ok"


class StepStart(_PartBase):
    type: Literal["step_start"] = "step_start"


class StepFinish(_PartBase):
    type: Literal["step_finish"] = "step_finish"
    reason: Literal["normal", "interrupted", "recursion_limit"] = "normal"


Part = UserText | AssistantText | ToolCall | ToolResult | StepStart | StepFinish
