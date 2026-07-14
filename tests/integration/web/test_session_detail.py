"""GET /api/sessions/{id}：真 archive → 历史帧序列。"""

from __future__ import annotations

from fastapi.testclient import TestClient

from agent_lg.web.app import create_app


def _settings(tmp_path):
    from agent_lg.config.settings import Settings
    return Settings(
        _env_file=None, LLM_API_KEY="k", LLM_BASE_URL="http://t",
        LLM_MODEL_ID="m", LLM_API_PROVIDER="litellm", LLM_MODEL_PROVIDER="openai",
        # archive 字段真实 alias 是 AGENT_LG_ARCHIVE_ENABLED / AGENT_LG_ARCHIVE_DIR
        AGENT_LG_ARCHIVE_ENABLED=True, AGENT_LG_ARCHIVE_DIR=str(tmp_path / "archive"),
        MCP_ENABLED=False,  # 显式关闭 MCP，避免测试尝试连真实 MCP server
    )


def test_session_detail_returns_frames(tmp_path) -> None:
    from agent_lg.archive.paths import resolve_archive_dir
    from agent_lg.archive.writer import ArchiveWriter
    from agent_lg.transcript.parts import AssistantText, UserText

    s = _settings(tmp_path)
    ad = resolve_archive_dir(s)
    w = ArchiveWriter(thread_id="hist1", archive_dir=ad)
    w.ensure_session(initial_user_input="q1")
    w.append_new([UserText(content="q1"), AssistantText(content="a1")])

    app = create_app(settings=s, mount_static=False)
    with TestClient(app) as client:  # lifespan 化后 with 触发 startup/shutdown
        resp = client.get("/api/sessions/hist1")
    assert resp.status_code == 200
    data = resp.json()
    assert data["session_id"] == "hist1"
    types = [f["type"] for f in data["frames"]]
    assert "user" in types
    assert "answer_end" in types


def test_session_detail_404_unknown(tmp_path) -> None:
    app = create_app(settings=_settings(tmp_path), mount_static=False)
    with TestClient(app) as client:  # lifespan 化后 with 触发 startup/shutdown
        resp = client.get("/api/sessions/nope")
    assert resp.status_code == 404
