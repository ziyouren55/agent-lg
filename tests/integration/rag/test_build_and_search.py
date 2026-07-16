"""真 Chroma + fake embedding 端到端验 build + 向量检索。

不调真实 embedding API:用 hash → 固定向量的 fake embedding。
LangChain 的 Embeddings 接口要求 embed_documents / embed_query。
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings


class FakeEmbeddings(Embeddings):
    """文本相同 → 向量相同;文本不同 → 向量不同。

    用 sha256 投影成固定 dim 维 float32 向量。dim 默认 64(够稳定排序,
    比 1536 快很多)。
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        # 把 32 字节 hash 重复到 dim*4 字节,按 float32 解出 dim 个值
        need_bytes = self.dim * 4
        raw = (h * (need_bytes // 32 + 1))[:need_bytes]
        return list(struct.unpack(f"{self.dim}f", raw))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


@pytest.fixture
def fake_rag_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """patch service 装配:store 用真 ChromaStore,embedder 用 FakeEmbeddings。

    build 和 search 都经 service 装配,patch 一处两边同源。
    """
    from agent_lg.rag import indexer as indexer_mod
    from agent_lg.rag import service as service_mod
    from agent_lg.rag.store import ChromaStore

    fake = FakeEmbeddings()

    class FakeEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return fake.embed_query(text)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return fake.embed_documents(texts)

    def _build_store(settings, *, fresh: bool = False):
        return ChromaStore(settings, fresh=fresh)

    def _build_embedder(settings):
        return FakeEmbedder()

    # indexer 直接 import 了 build_store/build_embedder → patch indexer 模块名
    monkeypatch.setattr(indexer_mod, "build_store", _build_store)
    monkeypatch.setattr(indexer_mod, "build_embedder", _build_embedder)
    # service.build_retriever 内部调本模块的 build_store/build_embedder → patch service 模块名
    monkeypatch.setattr(service_mod, "build_store", _build_store)
    monkeypatch.setattr(service_mod, "build_embedder", _build_embedder)
    return _build_embedder


@pytest.fixture
def rag_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)


class TestBuildAndSearch:
    def test_full_build_then_search_returns_hits(
        self, tmp_path: Path, rag_env, fake_rag_backend
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.rag.search import search

        (tmp_path / "a.md").write_text(
            "# Alpha\n\nAlpha document about apples.", encoding="utf-8"
        )
        settings = RagSettings()
        stats = build_index([tmp_path], settings=settings)
        assert stats.added >= 1

        results = search("apples", settings=settings)
        assert len(results) > 0
        assert results[0].source
        assert isinstance(results[0].text, str)

    def test_incremental_only_re_embeds_changed(
        self, tmp_path: Path, rag_env, fake_rag_backend
    ) -> None:
        from agent_lg.rag import RagSettings, build_index

        (tmp_path / "a.md").write_text("# A\n\nbody A", encoding="utf-8")
        (tmp_path / "b.md").write_text("# B\n\nbody B", encoding="utf-8")

        settings = RagSettings()
        first = build_index([tmp_path], settings=settings)
        assert first.added >= 2

        # 改 a.md
        (tmp_path / "a.md").write_text("# A\n\nbody A modified", encoding="utf-8")
        second = build_index([tmp_path], settings=settings)

        # b.md 没动 → 至少 1 unchanged;a.md 至少 1 加 + 1 删
        assert second.unchanged >= 1
        assert second.added >= 1
        assert second.deleted >= 1

    def test_rebuild_clears_old_data(
        self, tmp_path: Path, rag_env, fake_rag_backend
    ) -> None:
        from agent_lg.rag import RagSettings, build_index

        (tmp_path / "a.md").write_text("# A\n\nbody A", encoding="utf-8")
        settings = RagSettings()
        build_index([tmp_path], settings=settings)

        # 删 a.md 后 --rebuild,库应只剩 b.md 内容
        (tmp_path / "a.md").unlink()
        (tmp_path / "b.md").write_text("# B\n\nbody B", encoding="utf-8")
        stats = build_index([tmp_path], settings=settings, rebuild=True)

        # rebuild 把库清空再 add → unchanged=0, deleted=0, 全部走 add
        assert stats.unchanged == 0
        assert stats.deleted == 0
        assert stats.added >= 1


@pytest.fixture
def fake_rag_backend_qdrant(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """同 fake_rag_backend,但 store 用真 QdrantStore(嵌入式)。"""
    from agent_lg.rag import indexer as indexer_mod
    from agent_lg.rag import service as service_mod
    from agent_lg.rag.store import QdrantStore

    fake = FakeEmbeddings(dim=64)

    class FakeEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return fake.embed_query(text)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return fake.embed_documents(texts)

    def _build_store(settings, *, fresh: bool = False):
        return QdrantStore(settings, fresh=fresh)

    def _build_embedder(settings):
        return FakeEmbedder()

    monkeypatch.setattr(indexer_mod, "build_store", _build_store)
    monkeypatch.setattr(indexer_mod, "build_embedder", _build_embedder)
    monkeypatch.setattr(service_mod, "build_store", _build_store)
    monkeypatch.setattr(service_mod, "build_embedder", _build_embedder)
    return _build_embedder


@pytest.fixture
def rag_env_qdrant(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_STORE_BACKEND", "qdrant")
    monkeypatch.setenv("RAG_QDRANT_PATH", str(tmp_path / ".qdrant"))
    monkeypatch.setenv("RAG_EMBEDDING_DIM", "64")  # 对齐 FakeEmbeddings dim
    monkeypatch.chdir(tmp_path)


class TestBuildAndSearchQdrant:
    def test_full_build_then_search_returns_hits(
        self, tmp_path: Path, rag_env_qdrant, fake_rag_backend_qdrant
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.rag.search import search

        (tmp_path / "a.md").write_text(
            "# Alpha\n\nAlpha document about apples.", encoding="utf-8"
        )
        settings = RagSettings()
        stats = build_index([tmp_path], settings=settings)
        assert stats.added >= 1

        results = search("apples", settings=settings)
        # 只断「有命中 + 字段正确」,不断 score 绝对值(FakeEmbeddings 不归一化)
        assert len(results) > 0
        assert results[0].source
        assert isinstance(results[0].text, str)

    def test_incremental_only_re_embeds_changed(
        self, tmp_path: Path, rag_env_qdrant, fake_rag_backend_qdrant
    ) -> None:
        from agent_lg.rag import RagSettings, build_index

        (tmp_path / "a.md").write_text("# A\n\nbody A", encoding="utf-8")
        (tmp_path / "b.md").write_text("# B\n\nbody B", encoding="utf-8")
        settings = RagSettings()
        first = build_index([tmp_path], settings=settings)
        assert first.added >= 2

        (tmp_path / "a.md").write_text("# A\n\nbody A modified", encoding="utf-8")
        second = build_index([tmp_path], settings=settings)
        # b.md 没动 → 至少 1 unchanged(验证 existing_ids diff 在 Qdrant 上工作)
        assert second.unchanged >= 1
        assert second.added >= 1
        assert second.deleted >= 1
