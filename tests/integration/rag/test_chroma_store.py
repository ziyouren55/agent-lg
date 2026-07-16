"""ChromaStore 集成测——真 Chroma by-vector 往返(不 mock ChromaStore)。

守护 Q4 契约:绕开 Chroma 自动 embedding、直塞算好的向量。这是最容易出错
的一层(半私有 _collection.add + by-vector query),真跑 add→query→delete。
不调真 embedding API:向量是测试直接构造的定长 float list。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_chroma import Chroma

from agent_lg.errors.types import ConfigError
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import ChromaStore, Hit


@pytest.fixture
def rag_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RagSettings:
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)
    return RagSettings()


class TestChromaStoreByVector:
    def test_add_then_query_returns_nearest_hit(
        self, rag_settings: RagSettings
    ) -> None:
        store = ChromaStore(rag_settings, fresh=True)
        store.add(
            ids=["a", "b"],
            vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            metadatas=[
                {"source": "a.md", "section": "S", "text": "alpha"},
                {"source": "b.md", "section": "", "text": "beta"},
            ],
        )
        hits = store.query([1.0, 0.0, 0.0], k=2)
        assert len(hits) == 2
        assert isinstance(hits[0], Hit)
        # 与 [1,0,0] 最近的是 a(相似度最大 → 排第一)
        assert hits[0].id == "a"
        assert hits[0].metadata["source"] == "a.md"
        assert hits[0].metadata["text"] == "alpha"
        assert isinstance(hits[0].score, float)
        # score 方向契约:相似度越大越近 → 最近命中 score 不小于次近
        assert hits[0].score >= hits[1].score

    def test_existing_ids_reflects_adds_and_deletes(
        self, rag_settings: RagSettings
    ) -> None:
        store = ChromaStore(rag_settings, fresh=True)
        store.add(
            ids=["a", "b"],
            vectors=[[1.0, 0.0], [0.0, 1.0]],
            metadatas=[
                {"source": "a.md", "section": "", "text": "x"},
                {"source": "b.md", "section": "", "text": "y"},
            ],
        )
        assert store.existing_ids() == {"a", "b"}
        store.delete(["a"])
        assert store.existing_ids() == {"b"}

    def test_fresh_true_clears_old_data(self, rag_settings: RagSettings) -> None:
        store = ChromaStore(rag_settings, fresh=True)
        store.add(
            ids=["a"],
            vectors=[[1.0, 0.0]],
            metadatas=[{"source": "a.md", "section": "", "text": "x"}],
        )
        assert store.existing_ids() == {"a"}
        # 重新 fresh 打开同一路径 → 旧数据清空
        store2 = ChromaStore(rag_settings, fresh=True)
        assert store2.existing_ids() == set()

    def test_open_legacy_l2_store_non_fresh_raises(
        self, rag_settings: RagSettings
    ) -> None:
        # 先用默认 Chroma(不传 cosine 配置)建一个 L2 空间的 collection
        rag_settings.chroma_path.mkdir(parents=True, exist_ok=True)
        legacy = Chroma(
            collection_name="docs",
            embedding_function=None,
            persist_directory=str(rag_settings.chroma_path),
        )
        legacy._collection.add(
            ids=["a"],
            embeddings=[[1.0, 0.0]],
            documents=["x"],
            metadatas=[{"source": "a.md", "section": "", "text": "x"}],
        )
        # 非 fresh 打开旧 L2 库 → 响亮失败,要求 --rebuild(cosine 配置对已存库无效)
        with pytest.raises(ConfigError, match="cosine"):
            ChromaStore(rag_settings, fresh=False)
