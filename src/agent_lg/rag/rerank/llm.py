"""LLM listwise reranker:一次调用出重排编号序列。异常/畸形→退回原序(降级)。

同步:检索链保持 sync,用 chat model 的同步 with_structured_output(...).invoke,
不复用 async 的 LlmClient.call_structured(那是 agent turn 的封装,场景不同)。
"""
from __future__ import annotations

import logging

from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.rerank.models import RerankOrder
from agent_lg.rag.rerank.reorder import apply_order

logger = logging.getLogger(__name__)


class LLMReranker:
    """用 LLM 对候选 listwise 重排。构造注入 chat model。"""

    def __init__(self, chat_model: object) -> None:
        self._chat = chat_model

    def rerank(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        if not chunks:
            return chunks
        try:
            order = self._call_llm(query, chunks)
        except Exception:  # noqa: BLE001 — rerank 是纯优化层,任何异常退回原序
            logger.warning("rerank LLM 调用失败,退回向量原序", exc_info=True)
            return chunks
        if order is None:
            logger.warning("rerank 解析出 None,退回向量原序")
            return chunks
        return apply_order(chunks, order)

    def _call_llm(self, query: str, chunks: list[RetrievedChunk]) -> list[int] | None:
        listing = "\n".join(
            f"[{i}] {c.text[:500]}" for i, c in enumerate(chunks)
        )
        prompt = (
            "下面是针对一个问题检索到的候选片段,每条前面是编号。请判断每条与问题的"
            "相关性,按相关性从高到低输出编号列表。只输出编号,不要改动内容,每个编号"
            f"只出现一次。\n\n问题: {query}\n\n候选片段:\n{listing}"
        )
        structured = self._chat.with_structured_output(  # type: ignore[union-attr]
            RerankOrder, method="function_calling"
        )
        result = structured.invoke(prompt)
        if isinstance(result, RerankOrder):
            return result.order
        return None
