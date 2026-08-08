"""slash 命令在 tui 生效:/clear 清会话区、/help 出帮助、/exit 退出。"""
import pytest
from textual.containers import VerticalScroll
from textual.widgets import Static

from agent_lg.tui.app import AgentTuiApp
# 复用 test_app.py 的 _fake_runtime,但需全装配字段 → 构造真 TuiRuntime(fake LLM)
from agent_lg.tui.runtime import build_tui_runtime
from agent_lg.config.settings import Settings
from langchain_core.language_models.fake_chat_models import FakeListChatModel


def _settings() -> Settings:
    return Settings(_env_file=None, llm_api_key="k", llm_model_id="fake",
                    llm_api_provider="openai", mcp_enabled=False, archive_enabled=False)


@pytest.mark.asyncio
async def test_slash_help_outputs_to_log():
    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["x"]))
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        inp = app.query_one("#prompt")
        inp.value = "/help"
        await pilot.press("enter")
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        texts = " ".join(str(w.render()) for w in log.query(Static))
        assert "help" in texts.lower() or "命令" in texts


@pytest.mark.asyncio
async def test_slash_debug_on_intercepted():
    """/debug on (and /debug off) must show "不支持" notice, NOT an AttributeError."""
    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["x"]))
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        app.query_one("#prompt").value = "/debug on"
        await pilot.press("enter")
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        texts = " ".join(str(w.render()) for w in log.query(Static))
        assert "不支持" in texts, f"expected '不支持' in log, got: {texts!r}"
        assert "AttributeError" not in texts, f"unexpected AttributeError in log: {texts!r}"


@pytest.mark.asyncio
async def test_slash_resume_shows_deferred_notice():
    """/resume in tui must show a deferred-notice (not crash / not go through generic dispatch)."""
    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["x"]))
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        app.query_one("#prompt").value = "/resume"
        await pilot.press("enter")
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        texts = " ".join(str(w.render()) for w in log.query(Static))
        # Should show guidance to use CLI flag, not crash
        assert "tui" in texts.lower() or "agent-lg" in texts.lower(), (
            f"expected resume notice in log, got: {texts!r}"
        )
        assert "AttributeError" not in texts
        assert "Error" not in texts or "tui" in texts.lower()


@pytest.mark.asyncio
async def test_slash_clear_empties_log():
    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["x"]))
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        # 先放点东西
        app.query_one("#prompt").value = "/help"
        await pilot.press("enter"); await pilot.pause()
        assert len(app.query_one("#log", VerticalScroll).children) > 0
        app.query_one("#prompt").value = "/clear"
        await pilot.press("enter"); await pilot.pause()
        # /clear 后会话区清空(或仅留 clear 提示)
        log = app.query_one("#log", VerticalScroll)
        assert len(log.children) <= 1
