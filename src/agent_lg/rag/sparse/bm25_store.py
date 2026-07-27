"""ChromaSparseRetriever —— Chroma 无 sparse 能力,自建 rank_bm25 旁路磁盘索引。

Chroma 侧的 SparseRetriever 实现。索引完全独立于 Chroma 向量库,落盘到
settings.bm25_path。rank_bm25 无增量删 → index() 语义是全量重建(sparse 重建不花
embedding API 钱,成本可接受)。filter 无原生下推 → 算分后应用层筛。
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path

from agent_lg.rag.settings import RagSettings
from agent_lg.rag.sparse.analyzer import Analyzer
from agent_lg.rag.store import Hit, MetadataFilter

_logger = logging.getLogger(__name__)

_INDEX_FILE = "index.pkl"


def _prefixes_match(meta: dict[str, object], where: MetadataFilter) -> bool:
    """MetadataFilter → chunk metadata 前缀成员匹配(与 dense 侧同口径)。

    dense 侧靠 store 原生 where 下推;这里 rank_bm25 无 filter,算分后应用层筛。
    source_prefixes/section_prefixes 由 indexer 用 metadata.py 的前缀派生写入。
    """
    if where.source_prefix is not None:
        sp = meta.get("source_prefixes")
        if not isinstance(sp, list) or where.source_prefix not in sp:
            return False
    if where.section_prefix is not None:
        secp = meta.get("section_prefixes")
        if not isinstance(secp, list) or where.section_prefix not in secp:
            return False
    return True


class ChromaSparseRetriever:
    """rank_bm25 自建 sparse 检索。index=全量重建,query=BM25 打分+应用层 filter。"""

    def __init__(self, settings: RagSettings, *, analyzer: Analyzer) -> None:
        self._dir = Path(settings.bm25_path)
        self._analyzer = analyzer

    @property
    def _index_path(self) -> Path:
        return self._dir / _INDEX_FILE

    def _load(self) -> dict | None:
        if not self._index_path.exists():
            return None
        with self._index_path.open("rb") as f:
            return pickle.load(f)  # noqa: S301

    def index(
        self, ids: list[str], texts: list[str], metadatas: list[dict[str, object]]
    ) -> None:
        # 全量重建:分词后连同 ids/metadatas pickle 落盘。BM25Okapi 对象不落盘,
        # load 时用 corpus_tokens 现场重建(跨版本稳、重建快)。
        corpus_tokens = [self._analyzer.analyze(t) for t in texts]
        self._dir.mkdir(parents=True, exist_ok=True)
        with self._index_path.open("wb") as f:
            pickle.dump(
                {"ids": list(ids), "corpus_tokens": corpus_tokens,
                 "metadatas": list(metadatas)},
                f,
            )

    def query(
        self, query: str, k: int, *, where: MetadataFilter | None = None
    ) -> list[Hit]:
        data = self._load()
        if data is None or not data["ids"]:
            return []
        from rank_bm25 import BM25Okapi

        bm25 = BM25Okapi(data["corpus_tokens"])
        scores = bm25.get_scores(self._analyzer.analyze(query))
        ids, metas = data["ids"], data["metadatas"]
        # 组装 (id, score, meta),按 score 降序;filter 非空时应用层筛。
        # BM25Okapi 分数语义:
        #   正分  → 含 query 词且词较罕见,强命中,保留。
        #   负分  → 含 query 词但词在全语料太普遍(IDF 为负),弱命中但仍是真命中,保留
        #           (不用 <=0 截断——会误杀负分真命中,导致 filter 场景两文档都含同一词
        #            时 score 均为负,过滤后空集,filter 命中失效)。
        #   精确0 → 一个 query 词都没命中(所有词 TF=0),纯无关文档,丢弃,
        #           否则无关文档进候选池稀释下游 RRF/rerank。
        ranked = sorted(
            zip(ids, scores, metas), key=lambda t: t[1], reverse=True
        )
        out: list[Hit] = []
        for cid, score, meta in ranked:
            # 丢 score==0(query 词一个没命中=纯无关);留负分(含词但词太普遍的弱判别真命中)
            if score == 0:
                continue
            if where is not None and not where.is_empty() and not _prefixes_match(meta, where):
                continue
            out.append(Hit(id=cid, score=float(score), metadata=dict(meta)))
            if len(out) >= k:
                break
        return out

    def delete(self, ids: list[str]) -> None:
        # rank_bm25 无增量删;实务由 indexer 每次全量重建覆盖。此处从落盘索引剔除
        # 对应行,保持协议语义完整(单独调 delete 也生效)。
        data = self._load()
        if data is None:
            return
        drop = set(ids)
        keep = [
            (i, toks, m)
            for i, toks, m in zip(data["ids"], data["corpus_tokens"], data["metadatas"])
            if i not in drop
        ]
        self._dir.mkdir(parents=True, exist_ok=True)
        with self._index_path.open("wb") as f:
            pickle.dump(
                {"ids": [i for i, _, _ in keep],
                 "corpus_tokens": [t for _, t, _ in keep],
                 "metadatas": [m for _, _, m in keep]},
                f,
            )

    def existing_ids(self) -> set[str]:
        data = self._load()
        return set(data["ids"]) if data else set()
