"""web 图装了 spawn_subagent 工具(修复缺口②)。

守护契约:create_app 后主 agent 图的工具表含 spawn_subagent。正是缺口②
(web 没装 subagent,用户让它开 subagent 只能答'我没这能力')的漏网原因。
"""

from __future__ import annotations

from typing import Any, Sequence

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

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


def test_web_graph_has_spawn_subagent_tool(tmp_path, monkeypatch) -> None:
    fake = _FakeLLM(responses=[])
    monkeypatch.setattr("agent_lg.web.app.create_chat_model", lambda: fake)

    # 捕获 build_react_graph 收到的 tools
    captured: dict = {}
    import agent_lg.web.app as app_mod
    orig = app_mod.build_react_graph

    def _spy(*a, **kw):
        captured["tools"] = kw.get("tools", a[1] if len(a) > 1 else None)
        return orig(*a, **kw)

    monkeypatch.setattr(app_mod, "build_react_graph", _spy)

    # lifespan 化后 graph 在 startup 才建，必须进 with 块触发 lifespan
    app = create_app(settings=_settings(tmp_path), mount_static=False)
    with TestClient(app):
        pass  # lifespan startup 在此触发，captured["tools"] 在 startup 期间被填充

    tool_names = {t.name for t in captured["tools"]}
    assert "spawn_subagent" in tool_names
