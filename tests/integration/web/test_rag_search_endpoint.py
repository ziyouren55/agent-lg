"""集成:真 create_rag_app + TestClient + 真 Chroma(fake embedding)全链路。

不 mock route / search / build_retriever / ChromaStore —— 只 fake 外部 embedding API。
先 build_index 建临时库 → POST /api/rag/search → 断命中建的 doc。
"""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings


class FakeEmbeddings(Embeddings):
    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        need = self.dim * 4
        raw = (h * (need // 32 + 1))[:need]
        return list(struct.unpack(f"{self.dim}f", raw))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


@pytest.fixture
def fake_rag_backend(monkeypatch: pytest.MonkeyPatch):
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

    monkeypatch.setattr(indexer_mod, "build_store", _build_store)
    monkeypatch.setattr(indexer_mod, "build_embedder", _build_embedder)
    monkeypatch.setattr(service_mod, "build_store", _build_store)
    monkeypatch.setattr(service_mod, "build_embedder", _build_embedder)


@pytest.fixture
def rag_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)


def test_search_endpoint_returns_built_doc(
    tmp_path: Path, rag_env, fake_rag_backend
) -> None:
    from agent_lg.rag import RagSettings, build_index
    from agent_lg.web.rag_app import create_rag_app

    (tmp_path / "topic.md").write_text(
        "# Photosynthesis\n\nPlants convert sunlight into energy.",
        encoding="utf-8",
    )
    stats = build_index([tmp_path], settings=RagSettings())
    assert stats.added >= 1

    app = create_rag_app(mount_static=False)
    with TestClient(app) as client:
        resp = client.post("/api/rag/search", json={"query": "how plants make energy"})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["hits"]) > 0
    assert any("topic.md" in h["source"] for h in body["hits"])
    hit = body["hits"][0]
    assert set(hit.keys()) == {"source", "section", "text", "score"}


def test_search_endpoint_top_k_limits(
    tmp_path: Path, rag_env, fake_rag_backend
) -> None:
    from agent_lg.rag import RagSettings, build_index
    from agent_lg.web.rag_app import create_rag_app

    for i in range(5):
        (tmp_path / f"d{i}.md").write_text(f"# Doc {i}\n\nbody {i}", encoding="utf-8")
    build_index([tmp_path], settings=RagSettings())

    app = create_rag_app(mount_static=False)
    with TestClient(app) as client:
        resp = client.post("/api/rag/search", json={"query": "body", "top_k": 2})
    assert resp.status_code == 200
    assert len(resp.json()["hits"]) <= 2
