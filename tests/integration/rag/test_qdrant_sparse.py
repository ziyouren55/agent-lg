"""QdrantSparseRetriever 端到端:真 Qdrant 同 collection,dense 先建 sparse 后追加。"""

import pytest

from agent_lg.errors.types import ConfigError
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.sparse.analyzer import WhitespaceAnalyzer
from agent_lg.rag.sparse.qdrant_sparse import QdrantSparseRetriever
from agent_lg.rag.store import MetadataFilter, QdrantStore


def _settings(tmp_path):
    return RagSettings(
        embedding_base_url="http://x", embedding_api_key="k",
        store_backend="qdrant", qdrant_path=tmp_path / "qd",
        qdrant_collection="t_qsparse", embedding_dim=4,
        bm25_path=tmp_path / "bm25", hybrid_enabled=True,
    )


def test_qdrant_sparse_index_and_query(tmp_path):
    s = _settings(tmp_path)
    # dense point 先建(sparse update_vectors 依赖 point 已存)
    store = QdrantStore(s, fresh=True, with_sparse=True)
    store.add(
        ids=["c1", "c2"],
        vectors=[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
        metadatas=[
            {"source": "a.md", "section": "", "text": "cancel token", "source_prefixes": ["a.md"]},
            {"source": "b.md", "section": "", "text": "hello world", "source_prefixes": ["b.md"]},
        ],
    )
    sparse = QdrantSparseRetriever(s, analyzer=WhitespaceAnalyzer())
    sparse.index(
        ids=["c1", "c2"],
        texts=["cancel token", "hello world"],
        metadatas=[
            {"source": "a.md", "section": "", "text": "cancel token", "source_prefixes": ["a.md"]},
            {"source": "b.md", "section": "", "text": "hello world", "source_prefixes": ["b.md"]},
        ],
    )
    hits = sparse.query("cancel token", 5)
    assert hits and hits[0].id == "c1"
    # dense query 仍正常(sparse 追加未冲 dense)
    assert store.query([0.1, 0.2, 0.3, 0.4], k=5)[0].id == "c1"


def test_qdrant_sparse_filter(tmp_path):
    s = _settings(tmp_path)
    store = QdrantStore(s, fresh=True, with_sparse=True)
    metas = [
        {"source": "docs/a.md", "section": "", "text": "token here",
         "source_prefixes": ["docs", "docs/a.md"]},
        {"source": "notes/b.md", "section": "", "text": "token there",
         "source_prefixes": ["notes", "notes/b.md"]},
    ]
    store.add(ids=["c1", "c2"], vectors=[[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], metadatas=metas)
    sparse = QdrantSparseRetriever(s, analyzer=WhitespaceAnalyzer())
    sparse.index(ids=["c1", "c2"], texts=["token here", "token there"], metadatas=metas)
    hits = sparse.query("token", 5, where=MetadataFilter(source_prefix="docs"))
    assert [h.id for h in hits] == ["c1"]


def test_qdrant_sparse_index_raises_config_error_when_no_sparse_config(tmp_path):
    """collection 建于 hybrid 关时(无 sparse config),调 index 应抛 ConfigError。"""
    s = _settings(tmp_path)
    # with_sparse=False —— 建没有 sparse vector 配置的 collection
    store = QdrantStore(s, fresh=True, with_sparse=False)
    store.add(
        ids=["c1"],
        vectors=[[0.1, 0.2, 0.3, 0.4]],
        metadatas=[{"source": "a.md", "section": "", "text": "hello", "source_prefixes": ["a.md"]}],
    )
    sparse = QdrantSparseRetriever(s, analyzer=WhitespaceAnalyzer())
    with pytest.raises(ConfigError, match="--rebuild"):
        sparse.index(
            ids=["c1"],
            texts=["hello"],
            metadatas=[{"source": "a.md", "section": "", "text": "hello", "source_prefixes": ["a.md"]}],
        )
