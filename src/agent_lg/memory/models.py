"""记忆库 pydantic 数据模型。

纯数据定义，无 I/O，无业务逻辑。
"""
from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

MemoryType = Literal["user", "feedback", "project", "reference"]


def _coerce_json_list(v: Any) -> Any:
    """把被序列化成 JSON 字符串的 list 救回真正的 list。

    兼容部分模型/网关（如 bedrock claude）把数组字段序列化成 JSON 字符串传进
    tool_use 的行为。收到 str → json.loads；解析失败或结果非 list → 降级空列表
    （结构化提炼/召回宁可这轮空,也绝不因解析报错而崩）。非 str 输入原样透传，
    交给 pydantic 常规校验。供 memories / selected_files 等 list 字段共用。
    """
    if isinstance(v, str):
        try:
            loaded = json.loads(v)
        except (ValueError, TypeError):
            return []
        return loaded if isinstance(loaded, list) else []
    return v


class Memory(BaseModel):
    name: str
    description: str
    type: MemoryType
    origin_session_id: str = ""
    created_at: str = ""
    body: str


class MemoryIndexEntry(BaseModel):
    title: str
    file: str
    hook: str


class ExtractedMemory(BaseModel):
    name: str
    type: MemoryType
    description: str
    body: str
    update_target: str = ""


class ExtractResult(BaseModel):
    memories: list[ExtractedMemory] = Field(default_factory=list)

    @field_validator("memories", mode="before")
    @classmethod
    def _coerce_memories(cls, v: Any) -> Any:
        return _coerce_json_list(v)


class RecallSelection(BaseModel):
    selected_files: list[str] = Field(default_factory=list)

    @field_validator("selected_files", mode="before")
    @classmethod
    def _coerce_selected_files(cls, v: Any) -> Any:
        return _coerce_json_list(v)
