"""检索管线。

一条真实运行的检索链路,当下只有一个阶段(向量检索)。是规划里"问题重写/
答案重排"的家,但现在只装向量检索这一简单策略。加阶段 = 在标注位置插一步,
不改 retrieve 签名、不改调用方。

同步方法(Chroma similarity_search 同步;wrap_tool 已处理同步工具 cancel)。
未来重写/重排若需 LLM(async)再议 async 化。
"""

from __future__ import annotations

from agent_lg.rag.embedding import Embedder
from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.rerank.base import Reranker
from agent_lg.rag.store import Hit, MetadataFilter, VectorStore


def _hit_to_chunk(hit: Hit) -> RetrievedChunk:
    """Hit(id, score, metadata) → RetrievedChunk。从 metadata 取领域字段。"""
    meta = hit.metadata
    return RetrievedChunk(
        source=str(meta.get("source", "")),
        section=str(meta.get("section", "")),
        text=str(meta.get("text", "")),
        score=hit.score,
    )


class Retriever:
    """检索链路编排器。当下单阶段:向量检索。

    未来加阶段(重写/重排)在标注位置插,调用方永远只看到 retrieve()。
    """

    def __init__(
        self, embedder: Embedder, store: VectorStore, *, top_k: int,
        reranker: "Reranker | None" = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._top_k = top_k
        self._reranker = reranker

    def retrieve(
        self, query: str, *, top_k: int | None = None, where: MetadataFilter | None = None
    ) -> list[RetrievedChunk]:
        k = top_k or self._top_k
        # ── 未来插点: query = self._rewrite(query) ──  # 规划:问题重写
        vector = self._embedder.embed_query(query)
        hits = self._store.query(vector, k=k, where=where)
        chunks = [_hit_to_chunk(h) for h in hits]
        if self._reranker is not None:
            chunks = self._reranker.rerank(query, chunks)
        return chunks

