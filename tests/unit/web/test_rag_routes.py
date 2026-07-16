"""POST /api/rag/search 单元测:mock RAG core 边界 search(),断 route 层自身契约。

mock 的是 search()(外部 RAG core 边界),不是被测的 route 层——符合红线。
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_lg.rag.models import RetrievedChunk


def _app_with_router() -> FastAPI:
    from agent_lg.web.rag_routes import router
    app = FastAPI()
    app.include_router(router)
    return app


def test_search_happy_path_maps_hits(monkeypatch) -> None:
    captured: dict = {}

    def _fake_search(query, *, top_k=None, where=None, settings=None):
        captured["query"] = query
        captured["top_k"] = top_k
        return [
            RetrievedChunk(source="a.md", section="Intro", text="body", score=0.12),
            RetrievedChunk(source="b.md", section="", text="more", score=0.34),
        ]

    monkeypatch.setattr("agent_lg.web.rag_routes.search", _fake_search)
    with TestClient(_app_with_router()) as client:
        resp = client.post("/api/rag/search", json={"query": "apples"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "apples"
    assert len(body["hits"]) == 2
    assert body["hits"][0] == {
        "source": "a.md", "section": "Intro", "text": "body", "score": 0.12,
    }
    assert captured["query"] == "apples"
    assert captured["top_k"] is None  # 未传 → None


def test_search_passes_top_k(monkeypatch) -> None:
    captured: dict = {}

    def _fake_search(query, *, top_k=None, where=None, settings=None):
        captured["top_k"] = top_k
        return []

    monkeypatch.setattr("agent_lg.web.rag_routes.search", _fake_search)
    with TestClient(_app_with_router()) as client:
        resp = client.post("/api/rag/search", json={"query": "q", "top_k": 3})
    assert resp.status_code == 200
    assert captured["top_k"] == 3


def test_empty_query_returns_400(monkeypatch) -> None:
    monkeypatch.setattr("agent_lg.web.rag_routes.search", lambda *a, **k: [])
    with TestClient(_app_with_router()) as client:
        resp = client.post("/api/rag/search", json={"query": "   "})
    assert resp.status_code == 400


def test_search_error_returns_503(monkeypatch) -> None:
    def _boom(query, *, top_k=None, where=None, settings=None):
        raise RuntimeError("chroma path missing")

    monkeypatch.setattr("agent_lg.web.rag_routes.search", _boom)
    with TestClient(_app_with_router()) as client:
        resp = client.post("/api/rag/search", json={"query": "q"})
    assert resp.status_code == 503
    assert "chroma path missing" in resp.json()["detail"]
