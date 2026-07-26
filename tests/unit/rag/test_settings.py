"""RagSettings 单测。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError


class TestRagSettings:
    def test_missing_required_env_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 清掉所有 RAG_* 和可能从 .env 来的值
        for k in ("RAG_EMBEDDING_BASE_URL", "RAG_EMBEDDING_API_KEY"):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.chdir("/")  # 切到没有 .env 的目录
        from agent_lg.rag.settings import RagSettings

        with pytest.raises(ValidationError):
            RagSettings()

    def test_defaults(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://example.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-test")
        monkeypatch.chdir(tmp_path)
        from agent_lg.rag.settings import RagSettings

        s = RagSettings()
        assert s.embedding_model == "text-embedding-3-small"
        assert s.embedding_dim == 1536
        assert s.chunk_size == 512  # token（原 1000 字符）
        assert s.chunk_overlap == 75  # token（原 100 字符）
        assert s.top_k == 5
        assert s.embed_with_section is False
        assert str(s.chroma_path) == ".chroma"

    def test_overrides_via_env(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
        monkeypatch.setenv("RAG_TOP_K", "10")
        monkeypatch.setenv("RAG_CHUNK_SIZE", "2000")
        monkeypatch.setenv("RAG_EMBED_WITH_SECTION", "true")
        monkeypatch.chdir(tmp_path)
        from agent_lg.rag.settings import RagSettings

        s = RagSettings()
        assert s.top_k == 10
        assert s.chunk_size == 2000
        assert s.embed_with_section is True

    def test_qdrant_defaults(self, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
        monkeypatch.chdir(tmp_path)
        from agent_lg.rag.settings import RagSettings

        s = RagSettings()
        assert s.store_backend == "chroma"
        assert str(s.qdrant_path) == ".qdrant"
        assert s.qdrant_url == ""
        assert s.qdrant_collection == "docs"

    def test_qdrant_overrides_via_env(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
        monkeypatch.setenv("RAG_STORE_BACKEND", "qdrant")
        monkeypatch.setenv("RAG_QDRANT_URL", "http://localhost:6333")
        monkeypatch.setenv("RAG_QDRANT_COLLECTION", "mydocs")
        monkeypatch.chdir(tmp_path)
        from agent_lg.rag.settings import RagSettings

        s = RagSettings()
        assert s.store_backend == "qdrant"
        assert s.qdrant_url == "http://localhost:6333"
        assert s.qdrant_collection == "mydocs"


def test_chunk_defaults_are_token_units(monkeypatch) -> None:
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    from agent_lg.rag.settings import RagSettings

    s = RagSettings()
    assert s.chunk_size == 512  # token（原 1000 字符）
    assert s.chunk_overlap == 75  # token（原 100 字符）


def test_hybrid_settings_defaults(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "http://x")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "k")
    from agent_lg.rag.settings import RagSettings

    s = RagSettings()
    assert s.hybrid_enabled is False
    assert str(s.bm25_path) == ".bm25"
    assert s.sparse_top_k == 0


def test_hybrid_settings_env_override(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "http://x")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "k")
    monkeypatch.setenv("RAG_HYBRID_ENABLED", "true")
    monkeypatch.setenv("RAG_BM25_PATH", ".mybm25")
    monkeypatch.setenv("RAG_SPARSE_TOP_K", "30")
    from agent_lg.rag.settings import RagSettings

    s = RagSettings()
    assert s.hybrid_enabled is True
    assert str(s.bm25_path) == ".mybm25"
    assert s.sparse_top_k == 30
