"""create_rag_app:独立 app 装配契约 —— 含 /api/rag/search、不含 chat 链路、static 服 rag.html。"""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from agent_lg.web.rag_app import create_rag_app

_RAG_HTML = "<!doctype html><title>rag-search</title><div id=app></div>"
_ASSET_JS = "console.log('rag-bundle');"


def _make_dist(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "rag.html").write_text(_RAG_HTML, encoding="utf-8")
    (dist / "assets" / "rag.js").write_text(_ASSET_JS, encoding="utf-8")
    return dist


def _collect_paths(app) -> set[str]:
    """Flatten app.routes into a set of path strings.

    Starlette >=1.3 wraps included routers in ``_IncludedRouter`` (a dataclass
    without a ``.path`` attr).  Unwrap via ``.original_router.routes`` so the
    path-presence assertions work across versions.
    """
    paths: set[str] = set()
    for r in app.routes:
        if hasattr(r, "path"):
            paths.add(r.path)
        elif hasattr(r, "original_router"):
            for sr in getattr(r.original_router, "routes", []):
                if hasattr(sr, "path"):
                    paths.add(sr.path)
    return paths


def test_app_has_rag_route_not_chat_route() -> None:
    app = create_rag_app(mount_static=False)
    paths = _collect_paths(app)
    assert "/api/rag/search" in paths
    # 关键:chat 链路没混进来
    assert "/api/chat/stream" not in paths
    assert "/api/sessions" not in paths


def test_spa_fallback_serves_rag_html(tmp_path: Path) -> None:
    dist = _make_dist(tmp_path)
    app = create_rag_app(mount_static=True, static_dir=dist)
    with TestClient(app) as client:
        resp = client.get("/some/route")
        assert resp.status_code == 200
        assert resp.text == _RAG_HTML  # 服 rag.html,不是 index.html


def test_static_asset_served(tmp_path: Path) -> None:
    dist = _make_dist(tmp_path)
    app = create_rag_app(mount_static=True, static_dir=dist)
    with TestClient(app) as client:
        resp = client.get("/assets/rag.js")
        assert resp.status_code == 200
        assert resp.text == _ASSET_JS


def test_api_404_not_masked(tmp_path: Path) -> None:
    dist = _make_dist(tmp_path)
    app = create_rag_app(mount_static=True, static_dir=dist)
    with TestClient(app) as client:
        resp = client.get("/api/nope")
        assert resp.status_code == 404
        assert _RAG_HTML not in resp.text
