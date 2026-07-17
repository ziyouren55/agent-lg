"""QueryRewriter 接口。换重写策略 = 加一个实现类。同步(检索链保持 sync)。"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from agent_lg.rag.store import MetadataFilter


class RewriteResult(BaseModel):
    """重写产出:1或多个查询文本 + 可选过滤条件(Self-Query 用,首轮恒 None)。"""

    queries: list[str]
    filter: MetadataFilter | None = None


@runtime_checkable
class QueryRewriter(Protocol):
    """把用户 query 改写/扩展成更适合检索的形式。异常时退回原 query(实现保证)。"""

    def rewrite(self, query: str) -> RewriteResult: ...
