"""QdrantSparseRetriever —— Qdrant 原生 sparse,复用 dense 同 collection 的薄包装。

Qdrant 侧的 SparseRetriever 实现。sparse vector 与 dense 存同一 collection、同 point、
同 chunk_id;index 用 update_vectors 追加 sparse(见 plan 现状锚点3,upsert 会冲 dense)。
分词复用注入的同一 Analyzer(与 Chroma 侧口径一致)。existing_ids/delete 委托 dense
point 生命周期(不建第二索引)。vocab+idf 落盘保证 query/doc 打分口径一致。

query 路径只读编码:load 的 vocab 是 index 时落盘的快照，query 词若不在词表应跳过而非
新分配 id（新分配 id 在 doc 侧无对应向量分量，sparse 点积恒 0，且污染 vocab 快照）。
因此 query 路径不调 to_sparse_vector（它内部用 vocab.token_to_id 写 vocab），改为逐
token 用 vocab.get_id 只读查，None 则跳过。
"""
from __future__ import annotations

import logging
import pickle
from collections import Counter
from pathlib import Path

from agent_lg.errors.types import ConfigError
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.sparse.analyzer import Analyzer
from agent_lg.rag.sparse.vocab import Vocab, compute_idf, to_sparse_vector
from agent_lg.rag.store import (
    Hit,
    MetadataFilter,
    _get_qdrant_client,
    _point_id,
    _qdrant_filter,
)

_logger = logging.getLogger(__name__)

_VOCAB_FILE = "qdrant_vocab.pkl"


def _encode_query_readonly(
    tokens: list[str], vocab: Vocab, idf: dict[str, float]
) -> tuple[list[int], list[float]]:
    """Query 专用只读编码：vocab.get_id 查不到的 token 跳过，绝不写 vocab。

    与 to_sparse_vector 逻辑相同（tf×idf），但把 vocab.token_to_id（写）换成
    vocab.get_id（只读）。未知 token（get_id 返 None）或不在 idf 表的 token 均跳过。
    这保证 query 词不会在 vocab 里获得 doc 侧从未用过的 id，sparse 点积不会恒 0。
    """
    tf: Counter[str] = Counter(tokens)
    indices: list[int] = []
    values: list[float] = []
    for token, freq in tf.items():
        token_id = vocab.get_id(token)
        if token_id is None:
            continue  # 未知词：doc 侧无对应 sparse 分量，跳过
        weight = idf.get(token)
        if weight is None:
            continue  # idf 表里也没有（理论上与 vocab 同步，双重兜底）
        indices.append(token_id)
        values.append(float(freq) * weight)
    return indices, values


class QdrantSparseRetriever:
    """Qdrant 原生 sparse 薄包装。复用 dense collection,update_vectors 追加 sparse。"""

    def __init__(self, settings: RagSettings, *, analyzer: Analyzer) -> None:
        self._analyzer = analyzer
        self._collection = settings.qdrant_collection
        self._dir = Path(settings.bm25_path)
        if settings.qdrant_url:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(url=settings.qdrant_url)
        else:
            settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            self._client = _get_qdrant_client(str(settings.qdrant_path))

    @property
    def _vocab_path(self) -> Path:
        return self._dir / _VOCAB_FILE

    def _save_vocab(self, vocab: Vocab, idf: dict[str, float]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        with self._vocab_path.open("wb") as f:
            pickle.dump({"vocab": vocab.dump(), "idf": idf}, f)

    def _load_vocab(self) -> tuple[Vocab, dict[str, float]] | None:
        if not self._vocab_path.exists():
            return None
        with self._vocab_path.open("rb") as f:
            data = pickle.load(f)  # noqa: S301
        return Vocab.load(data["vocab"]), data["idf"]

    def index(
        self, ids: list[str], texts: list[str], metadatas: list[dict[str, object]]
    ) -> None:
        from qdrant_client.models import PointVectors, SparseVector

        corpus_tokens = [self._analyzer.analyze(t) for t in texts]
        idf = compute_idf(corpus_tokens)
        vocab = Vocab()
        updates: list[PointVectors] = []
        for cid, toks in zip(ids, corpus_tokens):
            indices, values = to_sparse_vector(toks, vocab, idf)
            updates.append(
                PointVectors(
                    id=_point_id(cid),
                    vector={"text": SparseVector(indices=indices, values=values)},
                )
            )
        if updates:
            # 检测 collection 是否有 sparse vector "text" 配置——防止 collection 建于
            # hybrid 关闭时、后来开 hybrid 但未 --rebuild 的静默失败场景。
            sparse_cfg = (
                self._client.get_collection(self._collection)
                .config.params.sparse_vectors
            )
            if not sparse_cfg or "text" not in sparse_cfg:
                raise ConfigError(
                    "Qdrant collection 未配置 sparse 向量(hybrid 需要)。"
                    "该 collection 可能建于 hybrid 关闭时。请用 --rebuild 重建索引以启用 hybrid。"
                )
            # update_vectors 只追加 sparse,保留 dense(见 plan 现状锚点3)
            self._client.update_vectors(
                collection_name=self._collection, points=updates
            )
        self._save_vocab(vocab, idf)
        _logger.debug(
            "qdrant sparse indexed %d chunks, vocab size=%d", len(ids), len(vocab)
        )

    def query(
        self, query: str, k: int, *, where: MetadataFilter | None = None
    ) -> list[Hit]:
        from qdrant_client.models import SparseVector

        loaded = self._load_vocab()
        if loaded is None:
            _logger.debug("qdrant sparse query: no vocab found, returning []")
            return []
        vocab, idf = loaded
        # 只读编码：get_id 查不到的 token 跳过，不写 vocab 快照
        indices, values = _encode_query_readonly(
            self._analyzer.analyze(query), vocab, idf
        )
        if not indices:
            _logger.debug("qdrant sparse query: all tokens OOV, returning []")
            return []
        res = self._client.query_points(
            collection_name=self._collection,
            query=SparseVector(indices=indices, values=values),
            using="text",
            limit=k,
            with_payload=True,
            query_filter=_qdrant_filter(where),
        )
        return [
            Hit(
                id=str(p.payload["chunk_id"]),
                score=float(p.score),
                metadata={key: val for key, val in p.payload.items() if key != "chunk_id"},
            )
            for p in res.points
        ]

    def existing_ids(self) -> set[str]:
        """委托 dense point 生命周期:sparse 与 dense 同 point,查 chunk_id payload。"""
        out: set[str] = set()
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection,
                limit=1000,
                with_payload=True,
                with_vectors=False,
                offset=offset,
            )
            out.update(str(p.payload["chunk_id"]) for p in points)
            if offset is None:
                break
        return out

    def delete(self, ids: list[str]) -> None:
        """委托 dense:删同 collection 的 point(sparse 随 point 一并删)。"""
        self._client.delete(
            collection_name=self._collection,
            points_selector=[_point_id(cid) for cid in ids],
        )
