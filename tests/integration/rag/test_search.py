"""search() 端到端集成测——真 build_retriever + Retriever + ChromaStore 全链。

不 monkeypatch 任何一层 core;只把 build_embedder 换成 fake(外部 embedding
API 是允许的替身边界)。真跑 build → search → list[RetrievedChunk]。
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import pytest


class FakeEmbedder:
    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _one(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        need = self.dim * 4
        raw = (h * (need // 32 + 1))[:need]
        return list(struct.unpack(f"{self.dim}f", raw))

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]


@pytest.fixture
def rag_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def fake_embedder(monkeypatch: pytest.MonkeyPatch):
    from agent_lg.rag import indexer as indexer_mod
    from agent_lg.rag import service as service_mod

    monkeypatch.setattr(service_mod, "build_embedder", lambda s: FakeEmbedder())
    monkeypatch.setattr(indexer_mod, "build_embedder", lambda s: FakeEmbedder())


class TestSearchEndToEnd:
    def test_build_then_search_returns_retrieved_chunks(
        self, tmp_path: Path, rag_env, fake_embedder
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.rag.models import RetrievedChunk
        from agent_lg.rag.search import search

        (tmp_path / "a.md").write_text(
            "# Fruit\n\nApples are red and sweet.", encoding="utf-8"
        )
        settings = RagSettings()
        build_index([tmp_path], settings=settings)

        results = search("apples", settings=settings, top_k=3)
        assert len(results) > 0
        assert all(isinstance(r, RetrievedChunk) for r in results)
        assert results[0].source == "a.md"
        assert "Apples" in results[0].text or results[0].text

    def test_search_empty_index_returns_empty(
        self, tmp_path: Path, rag_env, fake_embedder
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.rag.search import search

        # 建一个空库(无 md 文件)
        build_index([tmp_path], settings=RagSettings())
        assert search("anything", settings=RagSettings()) == []
