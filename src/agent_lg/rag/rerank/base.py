"""Reranker 接口。换 rerank 实现 = 加一个实现类。同步(检索链保持 sync)。"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from agent_lg.rag.models import RetrievedChunk


@runtime_checkable
class Reranker(Protocol):
    """对召回的 chunks 按与 query 的相关性重排。异常时退回原序(实现保证)。"""

    def rerank(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> list[RetrievedChunk]: ...
