"""prod StaticFiles + SPA fallback。

早期版本(2026-07-10)因 `frontend/dist` 常不存在,`create_app` 里 `if dist.is_dir()`
分支被静默跳过,static 挂载 + SPA fallback 契约从未被真验(测试只断
`status_code==200`,不验响应体来自 API 还是 fallback)。

本次(2026-07-15,修 fake-test-audit 🟡 静默-skip 类)让 `create_app` 的静态目录
可注入(`static_dir=`),测试造临时 dist 真挂载,断:
- /api/* 返 JSON(由 router 处理,不被 SPA fallback 截成 HTML)
- 未知前端路由回落 index.html(内容真是我们造的 index.html)
- /assets/* 由 StaticFiles 提供
零外部依赖(不需 npm build),转成常规必跑。
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from agent_lg.web.app import create_app

_INDEX_HTML = "<!doctype html><title>agent-lg-spa</title><div id=app></div>"
_ASSET_JS = "console.log('agent-lg-bundle');"


def _settings(tmp_path):
    from agent_lg.config.settings import Settings
    return Settings(
        _env_file=None, LLM_API_KEY="k", LLM_BASE_URL="http://t",
        LLM_MODEL_ID="m", LLM_API_PROVIDER="litellm", LLM_MODEL_PROVIDER="openai",
        ARCHIVE_ENABLED=True, ARCHIVE_DIR=str(tmp_path / "archive"),
        MCP_ENABLED=False,  # 显式关闭 MCP，避免测试尝试连真实 MCP server
    )


def _make_dist(tmp_path) -> Path:
    """造一个最小 SPA 产物目录(index.html + assets/app.js)。"""
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text(_INDEX_HTML, encoding="utf-8")
    (dist / "assets" / "app.js").write_text(_ASSET_JS, encoding="utf-8")
    return dist


def test_no_static_mode_api_still_works(tmp_path) -> None:
    app = create_app(settings=_settings(tmp_path), mount_static=False)
    with TestClient(app) as client:  # lifespan 化后 with 触发 startup/shutdown
        assert client.get("/api/sessions").status_code == 200


def test_api_returns_json_not_shadowed_by_spa_fallback(tmp_path) -> None:
    """真挂 static 时 /api/* 由 router 处理,返 JSON,不被 SPA fallback 截成 HTML。"""
    dist = _make_dist(tmp_path)
    app = create_app(
        settings=_settings(tmp_path), mount_static=True, static_dir=dist,
    )
    with TestClient(app) as client:
        resp = client.get("/api/sessions")
        assert resp.status_code == 200
        # 关键:响应体是 JSON(list),不是被 fallback 返回的 index.html
        assert "application/json" in resp.headers.get("content-type", "")
        assert isinstance(resp.json(), list)
        assert _INDEX_HTML not in resp.text  # 未被 SPA fallback 污染


def test_unknown_frontend_route_falls_back_to_index_html(tmp_path) -> None:
    """未知的前端路由(非 /api)回落 index.html —— SPA client-side routing 契约。"""
    dist = _make_dist(tmp_path)
    app = create_app(
        settings=_settings(tmp_path), mount_static=True, static_dir=dist,
    )
    with TestClient(app) as client:
        resp = client.get("/some/spa/route")
        assert resp.status_code == 200
        # 回落到我们造的 index.html(内容真匹配,不是 404 / 空)
        assert resp.text == _INDEX_HTML


def test_static_asset_served_from_dist(tmp_path) -> None:
    """/assets/* 由 StaticFiles 真实提供(证明 mount 分支确实生效)。"""
    dist = _make_dist(tmp_path)
    app = create_app(
        settings=_settings(tmp_path), mount_static=True, static_dir=dist,
    )
    with TestClient(app) as client:
        resp = client.get("/assets/app.js")
        assert resp.status_code == 200
        assert resp.text == _ASSET_JS


def test_api_404_not_masked_by_fallback(tmp_path) -> None:
    """/api/* 下的未知路径返 404(fallback 里 startswith('api') 显式抛 404),
    不被回落成 index.html —— 守护 /api 优先级。"""
    dist = _make_dist(tmp_path)
    app = create_app(
        settings=_settings(tmp_path), mount_static=True, static_dir=dist,
    )
    with TestClient(app) as client:
        resp = client.get("/api/nonexistent-endpoint")
        assert resp.status_code == 404
        assert _INDEX_HTML not in resp.text
