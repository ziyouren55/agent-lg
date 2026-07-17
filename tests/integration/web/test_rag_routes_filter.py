"""RAG 路由把 source_prefix/section_prefix 构造成 MetadataFilter 传给 search。"""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch):
    captured = {}

    def fake_search(query, *, top_k=None, where=None, settings=None):
        captured["where"] = where
        return []

    import agent_lg.web.rag_routes as routes

    monkeypatch.setattr(routes, "search", fake_search)
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app), captured


class TestRagRoutesFilter:
    def test_prefixes_passed_as_filter(self, client) -> None:
        c, captured = client
        r = c.post(
            "/api/rag/search",
            json={"query": "x", "source_prefix": "specs", "section_prefix": "设计"},
        )
        assert r.status_code == 200
        where = captured["where"]
        assert where is not None
        assert where.source_prefix == "specs"
        assert where.section_prefix == "设计"

    def test_no_prefix_still_works(self, client) -> None:
        c, captured = client
        r = c.post("/api/rag/search", json={"query": "x"})
        assert r.status_code == 200
        # 无 prefix → where 为空 filter（is_empty），检索不过滤
        assert captured["where"] is None or captured["where"].is_empty()
