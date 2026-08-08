"""run_tui 权限姿态翻转：装配 interactive=True（gate 从降级 allow 变 ask 挂起）。

被测契约 = run_tui 调 set_permission_context(interactive=True)。用 spy 捕获调用
参数（set_permission_context 是被 run_tui 调用的协作方，非被测契约本身，spy 合法）。
run_tui 后续会起 Textual App —— monkeypatch App.run_async 让它立即返回，不真跑 UI。

Patching strategy（与 test_run_tui_resume.py 对齐）:
  - get_settings 是 lazy-import inside run_tui → patch at "agent_lg.config.settings.get_settings"
    用 Settings(_env_file=None, ...) 构造，隔离本机 .env
  - set_permission_context 是 lazy-import inside run_tui from agent_lg.permissions.context →
    patch at "agent_lg.permissions.context.set_permission_context"
  - AgentTuiApp.run_async patched to a no-op so UI never launches
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from agent_lg.archive.store import NullSessionStore
from agent_lg.config.settings import Settings
from agent_lg.media.blob import FileBlobStore
from agent_lg.runtime.recursion import RuntimeRecursionConfig
from agent_lg.tui.runtime import TuiRuntime


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key="k",
        llm_model_id="fake",
        llm_api_provider="openai",
        mcp_enabled=False,
        archive_enabled=False,
    )


def _fake_runtime(settings: Settings) -> TuiRuntime:
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    return TuiRuntime(
        app=SimpleNamespace(),
        thread_id="test-tid",
        settings=settings,
        blob_store=FileBlobStore(Path("/tmp/agent-lg-test")),
        llm=FakeListChatModel(responses=["hi"]),
        session_store=NullSessionStore(),
        recursion_config=RuntimeRecursionConfig.from_settings(settings),
        system_prompt_text="(test)",
        tools_schema_text=None,
    )


@pytest.mark.asyncio
async def test_run_tui_sets_interactive_true() -> None:
    """run_tui 必须用 interactive=True 调用 set_permission_context（审批 UI 就绪）。"""
    from agent_lg.tui import app as tui_app_module

    settings = _settings()
    fake_rt = _fake_runtime(settings)

    captured: dict = {}

    def _spy_set_ctx(*, interactive: bool, ruleset=None) -> None:
        captured["interactive"] = interactive

    async def _noop_run_async(self, *a, **kw):  # type: ignore[override]
        return None

    args = argparse.Namespace(no_mcp=True, mcp_config=None, resume=None, continue_last=False)

    with (
        patch("agent_lg.tui.app.load_dotenv"),
        patch("agent_lg.config.settings.get_settings", return_value=settings),
        patch("agent_lg.permissions.context.set_permission_context", _spy_set_ctx),
        patch("agent_lg.tui.app.build_tui_runtime", AsyncMock(return_value=fake_rt)),
        patch.object(tui_app_module.AgentTuiApp, "run_async", _noop_run_async),
    ):
        await tui_app_module.run_tui(args)

    assert "interactive" in captured, "set_permission_context was never called"
    assert captured["interactive"] is True, (
        f"run_tui set interactive={captured['interactive']!r}, expected True"
    )
