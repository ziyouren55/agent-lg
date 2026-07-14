"""POST /api/chat/stream：fake LLM 跑一 turn，断言 SSE 帧序列。"""

from __future__ import annotations

import json
from typing import Any, Sequence

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from agent_lg.web.app import create_app


class _FakeLLM(FakeMessagesListChatModel):
    def bind_tools(self, tools: Sequence[Any], **_kw: Any) -> "_FakeLLM":  # noqa: ARG002
        return self


def _settings(tmp_path):
    from agent_lg.config.settings import Settings
    return Settings(
        _env_file=None, LLM_API_KEY="k", LLM_BASE_URL="http://t",
        LLM_MODEL_ID="m", LLM_API_PROVIDER="litellm", LLM_MODEL_PROVIDER="openai",
        # archive 字段的真实 alias 是 AGENT_LG_ARCHIVE_ENABLED / AGENT_LG_ARCHIVE_DIR
        AGENT_LG_ARCHIVE_ENABLED=True, AGENT_LG_ARCHIVE_DIR=str(tmp_path / "archive"),
    )


def _parse_sse(text: str) -> list[dict]:
    frames = []
    for line in text.splitlines():
        if line.startswith("data: "):
            frames.append(json.loads(line[len("data: "):]))
    return frames


def test_chat_stream_yields_answer_end_and_done(tmp_path, monkeypatch) -> None:
    # 让 create_app 用 fake LLM（monkeypatch create_chat_model）
    fake = _FakeLLM(responses=[AIMessage(content="你好，我是 agent。")])
    monkeypatch.setattr("agent_lg.web.app.create_chat_model", lambda: fake)

    app = create_app(settings=_settings(tmp_path), mount_static=False)
    with TestClient(app) as client:  # lifespan 化后 with 触发 startup/shutdown
        with client.stream("POST", "/api/chat/stream", json={"text": "hi"}) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())

    frames = _parse_sse(body)
    types = [f["type"] for f in frames]
    assert "answer_end" in types
    assert types[-1] == "done"
    # session_id 一致
    sids = {f["session_id"] for f in frames}
    assert len(sids) == 1


def test_chat_stream_reuses_session_id_when_provided(tmp_path, monkeypatch) -> None:
    fake = _FakeLLM(responses=[AIMessage(content="ok")])
    monkeypatch.setattr("agent_lg.web.app.create_chat_model", lambda: fake)
    app = create_app(settings=_settings(tmp_path), mount_static=False)
    with TestClient(app) as client:  # lifespan 化后 with 触发 startup/shutdown
        with client.stream("POST", "/api/chat/stream",
                           json={"session_id": "fixed123", "text": "hi"}) as resp:
            body = "".join(resp.iter_text())
    frames = _parse_sse(body)
    assert all(f["session_id"] == "fixed123" for f in frames)
