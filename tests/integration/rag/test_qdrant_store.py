"""QdrantStore 集成测——真 Qdrant 嵌入式 by-vector 往返(不 mock)。

守 score 方向契约 + chunk_id UUID 编解码往返 + metadata 契约(不漏 chunk_id)。
不调真 embedding API:向量是测试直接构造的定长 float list。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import Hit, QdrantStore


@pytest.fixture
def rag_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RagSettings:
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_STORE_BACKEND", "qdrant")
    monkeypatch.setenv("RAG_QDRANT_PATH", str(tmp_path / ".qdrant"))
    monkeypatch.setenv("RAG_EMBEDDING_DIM", "3")  # 测试用 3 维
    monkeypatch.chdir(tmp_path)
    return RagSettings()


class TestQdrantStoreByVector:
    def test_add_then_query_returns_nearest_hit(
        self, rag_settings: RagSettings
    ) -> None:
        store = QdrantStore(rag_settings, fresh=True)
        store.add(
            ids=["a1b2c3d4e5f60718", "b2c3d4e5f6071829"],
            vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            metadatas=[
                {"source": "a.md", "section": "S", "text": "alpha"},
                {"source": "b.md", "section": "", "text": "beta"},
            ],
        )
        hits = store.query([1.0, 0.0, 0.0], k=2)
        assert len(hits) == 2
        assert isinstance(hits[0], Hit)
        # 与 [1,0,0] 最近的是第一个 chunk → 相似度契约:排第一
        assert hits[0].id == "a1b2c3d4e5f60718"
        assert hits[0].metadata["source"] == "a.md"
        assert hits[0].metadata["text"] == "alpha"
        # score 方向:相似度降序(只断排序关系,不断绝对值)
        assert hits[0].score >= hits[1].score
        # metadata 契约:含领域键,不含内部 chunk_id
        assert set(hits[0].metadata) >= {"source", "section", "text"}
        assert "chunk_id" not in hits[0].metadata

    def test_existing_ids_roundtrips_original_chunk_id(
        self, rag_settings: RagSettings
    ) -> None:
        store = QdrantStore(rag_settings, fresh=True)
        store.add(
            ids=["a1b2c3d4e5f60718", "b2c3d4e5f6071829"],
            vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            metadatas=[
                {"source": "a.md", "section": "", "text": "x"},
                {"source": "b.md", "section": "", "text": "y"},
            ],
        )
        # 拿回的是原始 16 位 hex chunk_id,不是 UUID
        assert store.existing_ids() == {"a1b2c3d4e5f60718", "b2c3d4e5f6071829"}
        store.delete(["a1b2c3d4e5f60718"])
        assert store.existing_ids() == {"b2c3d4e5f6071829"}

    def test_fresh_true_clears_old_data(self, rag_settings: RagSettings) -> None:
        # 嵌入式 Qdrant 对数据目录持有排他文件锁——必须 close() 释放锁,
        # 才能在同路径上建第二个实例(fresh=True 重建场景)。
        with QdrantStore(rag_settings, fresh=True) as store:
            store.add(
                ids=["a1b2c3d4e5f60718"],
                vectors=[[1.0, 0.0, 0.0]],
                metadatas=[{"source": "a.md", "section": "", "text": "x"}],
            )
            assert store.existing_ids() == {"a1b2c3d4e5f60718"}
        store2 = QdrantStore(rag_settings, fresh=True)
        assert store2.existing_ids() == set()
        store2.close()

    def test_max_hex_chunk_id_no_overflow(self, rag_settings: RagSettings) -> None:
        # 最大 16 位 hex(int 映射会溢出 int64),UUID 映射应无恙
        store = QdrantStore(rag_settings, fresh=True)
        store.add(
            ids=["ffffffffffffffff"],
            vectors=[[1.0, 0.0, 0.0]],
            metadatas=[{"source": "f.md", "section": "", "text": "z"}],
        )
        assert store.existing_ids() == {"ffffffffffffffff"}
