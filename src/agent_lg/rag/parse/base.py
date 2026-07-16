"""Parser 接口。换格式支持 = 加一个实现。"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from agent_lg.rag.parse.models import ParsedDocument


@runtime_checkable
class Parser(Protocol):
    """把一个文件解析成 ParsedDocument。"""

    def parse(self, text: str, *, source: str) -> ParsedDocument: ...
