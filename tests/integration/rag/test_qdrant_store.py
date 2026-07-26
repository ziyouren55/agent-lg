"""QdrantStore 集成测——真 Qdrant 嵌入式 by-vector 往返(不 mock)。

守 score 方向契约 + chunk_id UUID 编解码往返 + metadata 契约(不漏 chunk_id)。
不调真 embedding API:向量是测试直接构造的定长 float list。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import Hit, QdrantStore, _QDRANT_CLIENTS, close_qdrant_clients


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
        # fresh=True 在复用的 client 上 delete+create collection 清空——
        # 无需 close、无需释放文件锁(client 按 path 复用共享)。
        store = QdrantStore(rag_settings, fresh=True)
        store.add(
            ids=["a1b2c3d4e5f60718"],
            vectors=[[1.0, 0.0, 0.0]],
            metadatas=[{"source": "a.md", "section": "", "text": "x"}],
        )
        assert store.existing_ids() == {"a1b2c3d4e5f60718"}
        store2 = QdrantStore(rag_settings, fresh=True)
        assert store2.existing_ids() == set()

    def test_max_hex_chunk_id_no_overflow(self, rag_settings: RagSettings) -> None:
        # 最大 16 位 hex(int 映射会溢出 int64),UUID 映射应无恙
        store = QdrantStore(rag_settings, fresh=True)
        store.add(
            ids=["ffffffffffffffff"],
            vectors=[[1.0, 0.0, 0.0]],
            metadatas=[{"source": "f.md", "section": "", "text": "z"}],
        )
        assert store.existing_ids() == {"ffffffffffffffff"}

    def test_two_stores_same_path_no_lock_conflict(
        self, rag_settings: RagSettings
    ) -> None:
        # 复现上层真实调用模式:build_store() 建实例 A(indexer 用,不 close)→
        # 紧接着 build_store() 建实例 B(search 用)。嵌入式 Qdrant 对数据目录持
        # 排他文件锁,若每个 store 各新建 client,实例 B 会抛
        # RuntimeError: Storage folder ... is already accessed by another instance。
        # 按 path 复用 client 后无锁冲突——这是本次根因修复的验收锚点。
        store_a = QdrantStore(rag_settings, fresh=True)  # 模拟 build:不 close
        store_a.add(
            ids=["a1b2c3d4e5f60718", "b2c3d4e5f6071829"],
            vectors=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            metadatas=[
                {"source": "a.md", "section": "", "text": "alpha"},
                {"source": "b.md", "section": "", "text": "beta"},
            ],
        )
        # 模拟 search:实例 A 仍活着(未 close),同路径建实例 B——不应抛锁冲突
        store_b = QdrantStore(rag_settings, fresh=False)
        assert store_b.existing_ids() == {"a1b2c3d4e5f60718", "b2c3d4e5f6071829"}
        hits = store_b.query([1.0, 0.0, 0.0], k=2)
        assert len(hits) == 2
        assert hits[0].id == "a1b2c3d4e5f60718"
        assert hits[0].score >= hits[1].score


class TestCloseQdrantClients:
    """close_qdrant_clients() 进程边界显式锁释放——TDD 验收锚点。"""

    def test_close_clears_client_cache(self, rag_settings: RagSettings) -> None:
        """close_qdrant_clients() 后 _QDRANT_CLIENTS 缓存为空。"""
        # 创建一个 QdrantStore 让 client 进缓存
        QdrantStore(rag_settings, fresh=True)
        qdrant_path = str(rag_settings.qdrant_path)
        assert qdrant_path in _QDRANT_CLIENTS, "前置：client 应已缓存"

        close_qdrant_clients()

        assert len(_QDRANT_CLIENTS) == 0, "close 后缓存应为空"

    def test_close_then_reopen_no_lock_conflict(
        self, rag_settings: RagSettings
    ) -> None:
        """close_qdrant_clients() 释放锁后，同路径可重新建 QdrantStore（模拟两次 CLI 顺序执行）。"""
        # 第一次"CLI run"：建 store，用完，显式 close
        store1 = QdrantStore(rag_settings, fresh=True)
        store1.add(
            ids=["a1b2c3d4e5f60718"],
            vectors=[[1.0, 0.0, 0.0]],
            metadatas=[{"source": "a.md", "section": "", "text": "alpha"}],
        )
        close_qdrant_clients()  # 模拟 CLI 进程退出前显式释放

        # 第二次"CLI run"：同路径重新建 store，不应抛 RuntimeError 锁冲突
        store2 = QdrantStore(rag_settings, fresh=False)
        hits = store2.query([1.0, 0.0, 0.0], k=1)
        assert len(hits) == 1
        assert hits[0].id == "a1b2c3d4e5f60718"
        close_qdrant_clients()  # 收尾


def test_qdrant_store_with_sparse_creates_sparse_config(tmp_path):
    from agent_lg.rag.settings import RagSettings
    from agent_lg.rag.store import QdrantStore

    s = RagSettings(
        embedding_base_url="http://x", embedding_api_key="k",
        store_backend="qdrant", qdrant_path=tmp_path / "qd",
        qdrant_collection="t_sparse", embedding_dim=4,
    )
    store = QdrantStore(s, fresh=True, with_sparse=True)
    # 建库后 dense add/query 仍正常(匿名 dense 未受影响)
    store.add(
        ids=["c1"], vectors=[[0.1, 0.2, 0.3, 0.4]],
        metadatas=[{"source": "a", "section": "", "text": "hello"}],
    )
    hits = store.query([0.1, 0.2, 0.3, 0.4], k=5)
    assert hits and hits[0].id == "c1"
    # collection 含 sparse 配置
    info = store._client.get_collection("t_sparse")
    assert "text" in (info.config.params.sparse_vectors or {})
