"""web 每 turn 从 archive 重建上下文(修复缺口①)。

守护契约:打开有历史的 session 发新消息 → run_turn 收到的 initial transcript
含历史 Parts。这正是 Phase 1 review 漏掉、导致"打开旧会话无上下文"bug 的场景。
"""

from __future__ import annotations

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
        AGENT_LG_ARCHIVE_ENABLED=True, AGENT_LG_ARCHIVE_DIR=str(tmp_path / "archive"),
    )


def _seed_session(settings, session_id: str) -> None:
    """用 ArchiveWriter 造一个有历史的 session。"""
    from agent_lg.archive.paths import resolve_archive_dir
    from agent_lg.archive.writer import ArchiveWriter
    from agent_lg.transcript.parts import AssistantText, UserText

    ad = resolve_archive_dir(settings)
    w = ArchiveWriter(thread_id=session_id, archive_dir=ad)
    w.ensure_session(initial_user_input="旧问题")
    w.append_new([UserText(content="旧问题"), AssistantText(content="旧回答是42")])


def test_reopen_session_rebuilds_history_into_run_turn(tmp_path, monkeypatch) -> None:
    s = _settings(tmp_path)
    _seed_session(s, "sess1")

    fake = _FakeLLM(responses=[AIMessage(content="基于历史的新回答")])
    monkeypatch.setattr("agent_lg.web.app.create_chat_model", lambda: fake)

    # 捕获 run_turn 收到的 history_parts
    captured: dict = {}
    import agent_lg.web.driver as driver_mod
    orig = driver_mod.run_turn

    def _spy(app, user_input, **kw):
        captured["history_parts"] = kw.get("history_parts")
        captured["archive_thread_id"] = kw.get("archive_thread_id")
        captured["thread_id"] = kw.get("thread_id")
        return orig(app, user_input, **kw)

    monkeypatch.setattr(driver_mod, "run_turn", _spy)

    app = create_app(settings=s, mount_static=False)
    with TestClient(app) as client:  # lifespan 化后 with 触发 startup/shutdown
        with client.stream("POST", "/api/chat/stream",
                           json={"session_id": "sess1", "text": "新问题"}) as resp:
            assert resp.status_code == 200
            "".join(resp.iter_text())

    # 契约:run_turn 收到历史 Parts
    hp = captured["history_parts"]
    assert hp is not None and len(hp) >= 2
    contents = [getattr(p, "content", None) for p in hp]
    assert "旧问题" in contents and "旧回答是42" in contents
    # archive id 稳定 = session_id;checkpoint id 临时 ≠ session_id
    assert captured["archive_thread_id"] == "sess1"
    assert captured["thread_id"] != "sess1"


def test_new_session_empty_history(tmp_path, monkeypatch) -> None:
    """全新 session(archive 无记录)→ history_parts 为空 list,不报错。"""
    s = _settings(tmp_path)
    fake = _FakeLLM(responses=[AIMessage(content="ok")])
    monkeypatch.setattr("agent_lg.web.app.create_chat_model", lambda: fake)

    captured: dict = {}
    import agent_lg.web.driver as driver_mod
    orig = driver_mod.run_turn

    def _spy(app, user_input, **kw):
        captured["history_parts"] = kw.get("history_parts")
        return orig(app, user_input, **kw)

    monkeypatch.setattr(driver_mod, "run_turn", _spy)

    app = create_app(settings=s, mount_static=False)
    with TestClient(app) as client:  # lifespan 化后 with 触发 startup/shutdown
        with client.stream("POST", "/api/chat/stream", json={"text": "首次提问"}) as resp:
            assert resp.status_code == 200
            "".join(resp.iter_text())

    assert captured["history_parts"] == []
