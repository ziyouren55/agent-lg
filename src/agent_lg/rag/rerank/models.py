"""LLM listwise rerank 的 structured output schema。"""
from __future__ import annotations

from pydantic import BaseModel, Field


class RerankOrder(BaseModel):
    """LLM 输出:按相关性从高到低排列的候选编号(0-based 索引)。"""

    order: list[int] = Field(
        description="候选编号列表,按与问题的相关性从高到低排;每个编号只出现一次"
    )
