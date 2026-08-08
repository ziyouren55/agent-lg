"""unit tests for run_tui lifecycle: MCP start/stop + resume flag routing.

Focuses on run_tui() orchestration logic (the entry point). We do NOT
run a real Textual app here — we patch app.run_async to a no-op so we
can unit-test the lifecycle wiring (MCP start/stop, apply_to_checkpointer,
resume path) without driving the TUI event loop.

Patching strategy notes:
  - `build_tui_runtime` is imported at module level in app.py →
    patch at "agent_lg.tui.app.build_tui_runtime"
  - `get_settings` is lazy-imported inside run_tui from agent_lg.config.settings →
    patch at "agent_lg.config.settings.get_settings"
  - `McpManager` is lazy-imported from agent_lg.mcp →
    patch at "agent_lg.mcp.McpManager"
  - `set_permission_context` is lazy-imported from agent_lg.permissions.context →
    patch at "agent_lg.permissions.context.set_permission_context"
  - `resolve_latest`, `apply_to_checkpointer` are lazy-imported from agent_lg.cli.resume →
    patch at "agent_lg.cli.resume.<name>"
"""

from __future__ import annotations

import argparse
import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_lg.archive.store import NullSessionStore
from agent_lg.config.settings import Settings
from agent_lg.media.blob import FileBlobStore
from agent_lg.runtime.recursion import RuntimeRecursionConfig
from agent_lg.tui.runtime import TuiRuntime


def _make_args(
    *,
    no_mcp: bool = True,
    mcp_config=None,
    resume=None,
    continue_last: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        no_mcp=no_mcp,
        mcp_config=mcp_config,
        resume=resume,
        continue_last=continue_last,
    )


def _settings(*, archive_enabled: bool = False, mcp_enabled: bool = False) -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key="k",
        llm_model_id="fake",
        llm_api_provider="openai",
        mcp_enabled=mcp_enabled,
        archive_enabled=archive_enabled,
    )


def _fake_runtime(settings: Settings) -> TuiRuntime:
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    return TuiRuntime(
        app=SimpleNamespace(),
        thread_id="original-tid",
        settings=settings,
        blob_store=FileBlobStore(Path("/tmp/agent-lg-test")),
        llm=FakeListChatModel(responses=["hi"]),
        session_store=NullSessionStore(),
        recursion_config=RuntimeRecursionConfig.from_settings(settings),
        system_prompt_text="(test)",
        tools_schema_text=None,
    )


async def _noop_run_async(self):  # type: ignore[override]
    pass


@pytest.mark.asyncio
async def test_run_tui_mcp_lifecycle() -> None:
    """MCP manager.start() and .stop() are called in order; stop is in finally."""
    from agent_lg.tui import app as tui_app_module

    settings = _settings(mcp_enabled=True)
    fake_rt = _fake_runtime(settings)

    call_log: list[str] = []
    mock_manager = MagicMock()
    mock_manager.start = AsyncMock(side_effect=lambda *a, **kw: call_log.append("start"))
    mock_manager.stop = AsyncMock(side_effect=lambda: call_log.append("stop"))

    run_async_calls: list[str] = []

    async def _tracking_run_async(self):  # type: ignore[override]
        run_async_calls.append("run")

    args = _make_args(no_mcp=False)  # enable MCP path

    with (
        patch("agent_lg.tui.app.load_dotenv"),
        patch("agent_lg.config.settings.get_settings", return_value=settings),
        patch("agent_lg.permissions.context.set_permission_context"),
        patch("agent_lg.mcp.McpManager", return_value=mock_manager),
        patch("agent_lg.tui.app.build_tui_runtime", AsyncMock(return_value=fake_rt)),
        patch.object(tui_app_module.AgentTuiApp, "run_async", _tracking_run_async),
    ):
        await tui_app_module.run_tui(args)

    assert call_log == ["start", "stop"], f"MCP lifecycle wrong: {call_log}"
    assert run_async_calls == ["run"]


@pytest.mark.asyncio
async def test_run_tui_mcp_stop_on_exception() -> None:
    """MCP manager.stop() is called even if build_tui_runtime raises."""
    from agent_lg.tui import app as tui_app_module

    settings = _settings(mcp_enabled=True)

    call_log: list[str] = []
    mock_manager = MagicMock()
    mock_manager.start = AsyncMock(side_effect=lambda *a, **kw: call_log.append("start"))
    mock_manager.stop = AsyncMock(side_effect=lambda: call_log.append("stop"))

    async def _boom(*a, **kw):
        raise RuntimeError("build failed")

    args = _make_args(no_mcp=False)

    with (
        patch("agent_lg.tui.app.load_dotenv"),
        patch("agent_lg.config.settings.get_settings", return_value=settings),
        patch("agent_lg.permissions.context.set_permission_context"),
        patch("agent_lg.mcp.McpManager", return_value=mock_manager),
        patch("agent_lg.tui.app.build_tui_runtime", _boom),
    ):
        with pytest.raises(RuntimeError, match="build failed"):
            await tui_app_module.run_tui(args)

    assert "start" in call_log
    assert "stop" in call_log


@pytest.mark.asyncio
async def test_run_tui_no_mcp_flag_skips_manager() -> None:
    """--no-mcp flag skips McpManager construction entirely."""
    from agent_lg.tui import app as tui_app_module

    settings = _settings(mcp_enabled=True)  # settings says enabled, --no-mcp overrides
    fake_rt = _fake_runtime(settings)

    manager_constructed: list[bool] = []

    def _track_manager(*a, **kw):
        manager_constructed.append(True)
        return MagicMock()

    args = _make_args(no_mcp=True)

    with (
        patch("agent_lg.tui.app.load_dotenv"),
        patch("agent_lg.config.settings.get_settings", return_value=settings),
        patch("agent_lg.permissions.context.set_permission_context"),
        patch("agent_lg.mcp.McpManager", side_effect=_track_manager),
        patch("agent_lg.tui.app.build_tui_runtime", AsyncMock(return_value=fake_rt)),
        patch.object(tui_app_module.AgentTuiApp, "run_async", _noop_run_async),
    ):
        await tui_app_module.run_tui(args)

    assert not manager_constructed, "--no-mcp should skip McpManager construction"


@pytest.mark.asyncio
async def test_run_tui_resume_c_applies_checkpointer() -> None:
    """--continue/-c calls resolve_latest + apply_to_checkpointer + sets thread_id."""
    from agent_lg.tui import app as tui_app_module
    from agent_lg.archive.loader import LoadedSession
    from agent_lg.archive.index import SessionIndexEntry

    settings = _settings(archive_enabled=True)
    fake_rt = _fake_runtime(settings)

    fake_entry = SessionIndexEntry(
        thread_id="resumed-tid-000",
        title="test session",
        created_at=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        updated_at=datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc),
        part_count=3,
        last_part_id="abc123",
    )
    fake_loaded = LoadedSession(
        index_entry=fake_entry,
        parts=[],
        thread_id="resumed-tid-000",
        lock_stack=MagicMock(),
    )

    resolve_latest_calls: list[str] = []
    apply_calls: list[tuple] = []

    def _mock_resolve_latest(session_store):
        resolve_latest_calls.append("called")
        return fake_loaded

    async def _mock_apply(app, loaded, config):
        apply_calls.append((loaded.thread_id, config["configurable"]["thread_id"]))

    captured_thread_id: list[str] = []

    async def _capturing_run_async(self):  # type: ignore[override]
        captured_thread_id.append(self.thread_id)

    args = _make_args(no_mcp=True, continue_last=True)

    with (
        patch("agent_lg.tui.app.load_dotenv"),
        patch("agent_lg.config.settings.get_settings", return_value=settings),
        patch("agent_lg.permissions.context.set_permission_context"),
        patch("agent_lg.tui.app.build_tui_runtime", AsyncMock(return_value=fake_rt)),
        patch("agent_lg.cli.resume.resolve_latest", _mock_resolve_latest),
        patch("agent_lg.cli.resume.apply_to_checkpointer", _mock_apply),
        patch.object(tui_app_module.AgentTuiApp, "run_async", _capturing_run_async),
    ):
        await tui_app_module.run_tui(args)

    assert resolve_latest_calls == ["called"]
    assert apply_calls == [("resumed-tid-000", "resumed-tid-000")]
    assert captured_thread_id == ["resumed-tid-000"], (
        f"thread_id not updated to resumed value: {captured_thread_id}"
    )


@pytest.mark.asyncio
async def test_run_tui_resume_archive_disabled_skips() -> None:
    """--continue with archive disabled prints a notice and starts new session."""
    from agent_lg.tui import app as tui_app_module

    settings = _settings(archive_enabled=False)
    fake_rt = _fake_runtime(settings)
    apply_calls: list = []

    args = _make_args(no_mcp=True, continue_last=True)

    with (
        patch("agent_lg.tui.app.load_dotenv"),
        patch("agent_lg.config.settings.get_settings", return_value=settings),
        patch("agent_lg.permissions.context.set_permission_context"),
        patch("agent_lg.tui.app.build_tui_runtime", AsyncMock(return_value=fake_rt)),
        patch("agent_lg.cli.resume.apply_to_checkpointer", AsyncMock(side_effect=apply_calls.append)),
        patch.object(tui_app_module.AgentTuiApp, "run_async", _noop_run_async),
    ):
        await tui_app_module.run_tui(args)

    # apply_to_checkpointer must NOT have been called (archive disabled)
    assert not apply_calls, "apply_to_checkpointer called despite archive being disabled"
