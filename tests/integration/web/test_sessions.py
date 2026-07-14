"""GET /api/sessions：读真实 archive fixture 返 JSON 列表。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agent_lg.web.app import create_app


def _settings(tmp_path):
    from agent_lg.config.settings import Settings
    return Settings(
        _env_file=None, LLM_API_KEY="k", LLM_BASE_URL="http://t",
        LLM_MODEL_ID="m", LLM_API_PROVIDER="litellm", LLM_MODEL_PROVIDER="openai",
        # archive 字段的真实 alias 是 AGENT_LG_ARCHIVE_ENABLED / AGENT_LG_ARCHIVE_DIR
        AGENT_LG_ARCHIVE_ENABLED=True, AGENT_LG_ARCHIVE_DIR=str(tmp_path / "archive"),
        MCP_ENABLED=False,  # 显式关闭 MCP，避免测试尝试连真实 MCP server
    )


def test_sessions_empty_archive_returns_empty_list(tmp_path) -> None:
    app = create_app(settings=_settings(tmp_path), mount_static=False)
    with TestClient(app) as client:  # lifespan 化后 with 触发 startup/shutdown
        resp = client.get("/api/sessions")
    assert resp.status_code == 200
    assert resp.json() == []


def test_sessions_lists_written_session(tmp_path) -> None:
    """先用 ArchiveWriter 造一个 session，再 GET /api/sessions 见到它。"""
    from agent_lg.archive.writer import ArchiveWriter
    from agent_lg.transcript.parts import UserText

    s = _settings(tmp_path)
    from agent_lg.archive.paths import resolve_archive_dir
    ad = resolve_archive_dir(s)
    # ArchiveWriter 构造签名：keyword-only thread_id + archive_dir
    w = ArchiveWriter(thread_id="abc123", archive_dir=ad)
    w.ensure_session(initial_user_input="hello")
    w.append_new([UserText(content="hello")])

    app = create_app(settings=s, mount_static=False)
    with TestClient(app) as client:  # lifespan 化后 with 触发 startup/shutdown
        resp = client.get("/api/sessions")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["thread_id"] == "abc123"
