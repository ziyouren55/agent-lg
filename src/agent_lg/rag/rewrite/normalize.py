"""规范化改写:LLM 把口语/缩写/上下文缺失的 query 改写成一个更适合检索的 query。

同步;异常/None → 退回原 query(降级,纯优化层不劣化)。
"""
from __future__ import annotations

import logging

from agent_lg.rag.rewrite.base import RewriteResult
from agent_lg.rag.rewrite.models import NormalizedQuery

logger = logging.getLogger(__name__)


class NormalizeRewriter:
    def __init__(self, chat_model: object) -> None:
        self._chat = chat_model

    def rewrite(self, query: str) -> RewriteResult:
        try:
            new_q = self._call_llm(query)
        except Exception:  # noqa: BLE001 — 纯优化层,任何异常退回原 query
            logger.warning("规范化改写失败,退回原 query", exc_info=True)
            return RewriteResult(queries=[query])
        if not new_q:
            return RewriteResult(queries=[query])
        return RewriteResult(queries=[new_q])

    def _call_llm(self, query: str) -> str | None:
        prompt = (
            "把下面的用户问题改写成一个更适合文档检索的查询:补全省略的上下文、"
            "展开缩写、消解歧义、用更规范的术语,但保持原意。只输出改写后的查询。\n\n"
            f"用户问题: {query}"
        )
        structured = self._chat.with_structured_output(  # type: ignore[union-attr]
            NormalizedQuery, method="function_calling"
        )
        result = structured.invoke(prompt)
        if isinstance(result, NormalizedQuery):
            return result.query
        return None
