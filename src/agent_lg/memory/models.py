"""记忆库 pydantic 数据模型。

纯数据定义，无 I/O，无业务逻辑。
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MemoryType = Literal["user", "feedback", "project", "reference"]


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


class RecallSelection(BaseModel):
    selected_files: list[str] = Field(default_factory=list)
