"""重写 LLM structured output schema。"""
from __future__ import annotations

from pydantic import BaseModel, Field


class NormalizedQuery(BaseModel):
    """规范化改写输出:一个更适合检索的 query。"""

    query: str = Field(description="改写后的查询,补全上下文/消歧/术语规范化,保持原意")


class MultiQueries(BaseModel):
    """multi-query 输出:多个表达同一意图的查询变体。"""

    queries: list[str] = Field(description="表达同一检索意图的不同查询变体")
