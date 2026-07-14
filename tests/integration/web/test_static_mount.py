"""prod StaticFiles + SPA fallback。"""

from __future__ import annotations

from fastapi.testclient import TestClient

from agent_lg.web.app import create_app


def _settings(tmp_path):
    from agent_lg.config.settings import Settings
    return Settings(
        _env_file=None, LLM_API_KEY="k", LLM_BASE_URL="http://t",
        LLM_MODEL_ID="m", LLM_API_PROVIDER="litellm", LLM_MODEL_PROVIDER="openai",
        ARCHIVE_ENABLED=True, ARCHIVE_DIR=str(tmp_path / "archive"),
        MCP_ENABLED=False,  # 显式关闭 MCP，避免测试尝试连真实 MCP server
    )


def test_no_static_mode_api_still_works(tmp_path) -> None:
    app = create_app(settings=_settings(tmp_path), mount_static=False)
    with TestClient(app) as client:  # lifespan 化后 with 触发 startup/shutdown
        assert client.get("/api/sessions").status_code == 200


def test_api_not_shadowed_when_static_mounted(tmp_path, monkeypatch) -> None:
    """挂 static 时 /api/* 仍由 router 处理，不被 SPA fallback 截。

    frontend/dist 不存在时 mount 分支跳过，/api 正常——本测试主要守护
    「mount_static=True 不破坏 /api」。dist 存在场景留手测（Task 10）。
    """
    app = create_app(settings=_settings(tmp_path), mount_static=True)
    with TestClient(app) as client:  # lifespan 化后 with 触发 startup/shutdown
        assert client.get("/api/sessions").status_code == 200
