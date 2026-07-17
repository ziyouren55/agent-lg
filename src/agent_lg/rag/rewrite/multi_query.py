"""Multi-Query 扩展:LLM 生成多个查询变体,连同原 query 一起返回(去重保序)。

同步;异常/空 → 至少退回 [原 query](降级,不丢原始意图)。
"""
from __future__ import annotations

import logging

from agent_lg.rag.rewrite.base import RewriteResult
from agent_lg.rag.rewrite.models import MultiQueries

logger = logging.getLogger(__name__)


class MultiQueryRewriter:
    def __init__(self, chat_model: object, *, count: int) -> None:
        self._chat = chat_model
        self._count = count

    def rewrite(self, query: str) -> RewriteResult:
        try:
            variants = self._call_llm(query)
        except Exception:  # noqa: BLE001 — 纯优化层,异常退回原 query
            logger.warning("multi-query 改写失败,退回原 query", exc_info=True)
            return RewriteResult(queries=[query])
        # 原 query 始终保留在首位,变体去重追加(保原始意图不丢)
        out: list[str] = [query]
        for v in (variants or []):
            if v and v not in out:
                out.append(v)
        return RewriteResult(queries=out)

    def _call_llm(self, query: str) -> list[str] | None:
        prompt = (
            f"针对下面的用户问题,生成 {self._count} 个表达相同检索意图但用词/角度不同的"
            "查询变体(比如同义说法、更具体或更宽泛的表述),用于扩大文档召回覆盖。"
            "只输出变体查询列表。\n\n"
            f"用户问题: {query}"
        )
        structured = self._chat.with_structured_output(  # type: ignore[union-attr]
            MultiQueries, method="function_calling"
        )
        result = structured.invoke(prompt)
        if isinstance(result, MultiQueries):
            return result.queries
        return None
