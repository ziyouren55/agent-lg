"""Parser 接口。换格式支持 = 加一个实现。"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from agent_lg.rag.parse.models import ParsedDocument


@runtime_checkable
class Parser(Protocol):
    """把一个文件解析成 ParsedDocument。parse 收文件路径,各实现自己决定怎么读
    (md/txt 读文本、docx 等二进制读字节)。"""

    def parse(self, path: Path, *, source: str) -> ParsedDocument: ...
