"""检索管线。

统一链路:重写 → N 腿召回 → RRF 融合 → rerank → 收窄 top_k。
rewriter=None 时退化为单腿召回、RRF 单组透传,行为与旧版完全一致。

同步方法(检索链保持 sync;rewriter/reranker 均用同步 LLM 调用)。
"""

from __future__ import annotations

import logging

from agent_lg.rag.embedding import Embedder
from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.rerank.base import Reranker
from agent_lg.rag.rewrite.base import QueryRewriter
from agent_lg.rag.rewrite.fuse import rrf_fuse
from agent_lg.rag.sparse.base import SparseRetriever
from agent_lg.rag.store import Hit, MetadataFilter, VectorStore

logger = logging.getLogger(__name__)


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
    """检索链路编排器。统一链路:重写→N腿召回→RRF融合→rerank→收窄。

    rewriter=None → 单腿召回、RRF 单组透传,行为与旧版完全一致。
    """

    def __init__(
        self, embedder: Embedder, store: VectorStore, *, top_k: int,
        reranker: Reranker | None = None, rerank_fetch_k: int | None = None,
        rewriter: QueryRewriter | None = None,
        sparse: SparseRetriever | None = None, sparse_top_k: int = 0,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._top_k = top_k
        self._reranker = reranker
        # rerank 时的召回宽度:宽召回一个候选池喂 rerank,精排后再收窄到 top_k。
        # None → 不扩召回(只对 top_k 条重排,退化为窄池,rerank 提升空间有限)。
        self._rerank_fetch_k = rerank_fetch_k
        self._rewriter = rewriter
        self._sparse = sparse
        self._sparse_top_k = sparse_top_k

    def retrieve(
        self, query: str, *, top_k: int | None = None, where: MetadataFilter | None = None
    ) -> list[RetrievedChunk]:
        k = top_k or self._top_k
        fetch_k = k
        if self._reranker is not None and self._rerank_fetch_k is not None:
            fetch_k = max(k, self._rerank_fetch_k)

        # 1. 重写:无 rewriter → 单 query 退化(行为不变)
        if self._rewriter is not None:
            result = self._rewriter.rewrite(query)
            queries = result.queries or [query]
            eff_where = result.filter or where
        else:
            queries = [query]
            eff_where = where

        # 2. 每个 query 各召回 fetch_k 条(某腿失败跳过,不整体崩)。
        # leg_names 与 groups 一一对齐:失败腿既不 append group 也不 append name,
        # 保持 len(groups)==len(leg_names)(rrf_fuse 按索引取腿名)。
        groups: list[list[RetrievedChunk]] = []
        leg_names: list[str] = []
        for q in queries:
            try:
                vector = self._embedder.embed_query(q)
                hits = self._store.query(vector, k=fetch_k, where=eff_where)
                groups.append([_hit_to_chunk(h) for h in hits])
                leg_names.append("dense")
            except Exception:  # noqa: BLE001 — 单腿失败降级,剩余腿继续
                logger.warning("multi-query 某腿检索失败,跳过", exc_info=True)

        # sparse 腿(hybrid):用原 query(BM25 判词面,改写变体对词法召回无益且稀释),
        # 作为又一个 group 平权进 rrf_fuse。失败降级:跳过 sparse,dense 腿照常。
        if self._sparse is not None:
            sparse_k = self._sparse_top_k or fetch_k
            try:
                hits = self._sparse.query(query, sparse_k, where=eff_where)
                groups.append([_hit_to_chunk(h) for h in hits])
                leg_names.append("bm25")
            except Exception:  # noqa: BLE001 — sparse 腿失败降级,dense 腿继续
                logger.warning("sparse 腿检索失败,跳过", exc_info=True)

        # 3. RRF 融合去重(单组透传),截到 fetch_k。leg_names 标注每腿语义,
        #    融合诊断(fused_score/leg_ranks)随 chunk 产出,供 CLI 展示排查。
        chunks = rrf_fuse(groups, leg_names=leg_names)[:fetch_k] if groups else []

        # 4. rerank(用原 query——判的是与用户真实意图的相关性)
        if self._reranker is not None:
            chunks = self._reranker.rerank(query, chunks)

        # 5. 收窄
        return chunks[:k]

