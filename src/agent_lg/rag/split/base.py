"""Splitter 接口。换切分策略 = 换实现。"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from agent_lg.rag.parse.models import ParsedDocument
from agent_lg.rag.splitter import Chunk


@runtime_checkable
class Splitter(Protocol):
    """ParsedDocument → list[Chunk]。"""

    def split(self, doc: ParsedDocument) -> list[Chunk]: ...
