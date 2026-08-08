"""输入历史上下条 + 状态栏 token%。

三个测试：
1. test_up_arrow_recalls_history       — 基本历史召回
2. test_status_bar_shows_token_percent — turn 结束后状态栏有 token %
3. test_overlay_open_up_arrow_navigates_candidates — overlay 展开时上键归补全不走历史

历史机制：
  submit → _history 追加；up/down 在 overlay 关闭时翻历史；
  overlay 打开时（AutoCompleteList.is_on_screen == True）让 up/down 传给补全。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent_lg.config.settings import Settings
from agent_lg.tui.app import AgentTuiApp
from agent_lg.tui.runtime import build_tui_runtime


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key="k",
        llm_model_id="fake",
        llm_api_provider="openai",
        mcp_enabled=False,
        archive_enabled=False,
    )


async def _fake_run_turn(app, text, **kw):
    yield {"event": "on_chat_model_start", "data": {}}
    yield {"event": "on_chat_model_end", "data": {"output": None}}


@pytest.mark.asyncio
async def test_up_arrow_recalls_history(monkeypatch):
    """submit 'first msg' → 上键召回。"""
    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["x"]))
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        app.query_one("#prompt").value = "first msg"
        await pilot.press("enter")
        await pilot.pause()
        # After submit, history should contain "first msg"; input cleared
        assert app._history == ["first msg"]
        assert app.query_one("#prompt").value == ""

        # Focus input and press up to recall
        app.query_one("#prompt").focus()
        await pilot.press("up")
        await pilot.pause()
        assert app.query_one("#prompt").value == "first msg"


@pytest.mark.asyncio
async def test_history_multiple_entries_and_down_arrow(monkeypatch):
    """多条历史：up/up 翻两条；down 回来。"""
    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["x", "y"]))
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        # Submit first message
        app.query_one("#prompt").value = "msg one"
        await pilot.press("enter")
        await pilot.pause()

        # Submit second message
        app.query_one("#prompt").value = "msg two"
        await pilot.press("enter")
        await pilot.pause()

        assert app._history == ["msg one", "msg two"]

        # Focus and press up twice
        app.query_one("#prompt").focus()
        await pilot.press("up")
        await pilot.pause()
        assert app.query_one("#prompt").value == "msg two"

        await pilot.press("up")
        await pilot.pause()
        assert app.query_one("#prompt").value == "msg one"

        # press down to go forward again
        await pilot.press("down")
        await pilot.pause()
        assert app.query_one("#prompt").value == "msg two"

        # press down past end → empty
        await pilot.press("down")
        await pilot.pause()
        assert app.query_one("#prompt").value == ""


@pytest.mark.asyncio
async def test_status_bar_shows_token_percent(monkeypatch):
    """turn 结束后状态栏应显示 token% 字符串（'%' in text）。

    使用 SimpleNamespace mock 的 _agent_app.aget_state 返回带 last_input_tokens=100。
    """
    import asyncio

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["x"]))
    app = AgentTuiApp(rt)

    # Mock aget_state to return last_input_tokens=100 and empty transcript
    async def _fake_aget_state(config):
        return SimpleNamespace(values={"last_input_tokens": 100, "transcript": []})

    app._agent_app = SimpleNamespace(aget_state=_fake_aget_state)

    async with app.run_test() as pilot:
        app.query_one("#prompt").value = "hello"
        await pilot.press("enter")
        # Wait for turn to complete and status to refresh
        for _ in range(30):
            await pilot.pause(0.05)
            status_widget = app.query_one("#status")
            txt = str(status_widget.render())
            if "%" in txt:
                break
        status_widget = app.query_one("#status")
        txt = str(status_widget.render())
        assert "%" in txt, f"status bar did not show token%: {txt!r}"


@pytest.mark.asyncio
async def test_overlay_open_up_arrow_navigates_candidates(monkeypatch):
    """overlay 展开时 up 键不触发历史。

    检测机制：_is_autocomplete_open() 返回 True 时 action_history_prev 提前 return。
    用 monkeypatch 强制 _is_autocomplete_open → True，确保无论候选是否真的渲染
    都能确定性地验证该分支（避免依赖环境中 /he 候选存在，消除条件逃跑路径）。
    """
    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["x"]))
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        # Submit a message so history has an entry
        app.query_one("#prompt").value = "first msg"
        await pilot.press("enter")
        await pilot.pause()
        assert app._history == ["first msg"]
        assert app._history_idx is None

        # Force overlay-open state deterministically
        monkeypatch.setattr(app, "_is_autocomplete_open", lambda: True)

        # Set a recognisable value in the prompt so we can detect if history fires
        app.query_one("#prompt").focus()
        app.query_one("#prompt").value = "current text"

        # Call action directly — overlay is "open", so history must NOT trigger
        app.action_history_prev()
        await pilot.pause()

        # _history_idx must still be None (history not triggered)
        assert app._history_idx is None, (
            f"history was triggered while overlay was open: _history_idx={app._history_idx}"
        )
        # Input value must NOT have changed to the history entry
        assert app.query_one("#prompt").value == "current text", (
            "history incorrectly recalled while overlay was 'open'"
        )

        # Sanity: with overlay closed, action_history_prev DOES recall history
        monkeypatch.setattr(app, "_is_autocomplete_open", lambda: False)
        app.action_history_prev()
        await pilot.pause()
        assert app.query_one("#prompt").value == "first msg", (
            "history not recalled when overlay is closed"
        )
