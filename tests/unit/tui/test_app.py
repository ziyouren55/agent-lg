"""AgentTuiApp 测试：输入提交起 turn、ESC 中止、Ctrl+C 退出。

turn worker 里的 run_turn 用假 async gen 注入（假的是上游 agent 产出，
不是 sink 渲染契约本身 → 不违反红线1；渲染契约在 test_event_sink 测）。
"""

from types import SimpleNamespace

import pytest

from agent_lg.tui.app import AgentTuiApp
from agent_lg.tui.runtime import TuiRuntime
from agent_lg.tui.widgets import UserMessage


def _fake_runtime() -> TuiRuntime:
    # app 只需能被 run_turn 桩接受；这里给个占位对象，run_turn 被 monkeypatch。
    return TuiRuntime(app=SimpleNamespace(), thread_id="tid-test")


@pytest.mark.asyncio
async def test_submit_mounts_user_message(monkeypatch):
    # 桩 run_turn：yield 一个 start + end，不真跑 graph。
    async def _fake_run_turn(app, text, **kwargs):
        yield {"event": "on_chat_model_start", "data": {}}
        yield {"event": "on_chat_model_end", "data": {"output": None}}

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)
    app = AgentTuiApp(_fake_runtime())
    async with app.run_test() as pilot:
        await pilot.press(*"hello")
        await pilot.press("enter")
        await pilot.pause()
        from textual.containers import VerticalScroll
        log = app.query_one("#log", VerticalScroll)
        msgs = log.query(UserMessage)
        assert len(msgs) == 1
        # Static has no .renderable; use str(w.render()) to get plain text
        assert "hello" in str(msgs.first().render())


@pytest.mark.asyncio
async def test_escape_cancels_token(monkeypatch):
    started = {"token": None}

    async def _slow_run_turn(app, text, **kwargs):
        started["token"] = kwargs.get("token")
        yield {"event": "on_chat_model_start", "data": {}}
        # 模拟长时间运行：等被取消
        import asyncio
        await asyncio.sleep(5)

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _slow_run_turn)
    app = AgentTuiApp(_fake_runtime())
    async with app.run_test() as pilot:
        await pilot.press(*"hi")
        await pilot.press("enter")
        await pilot.pause()
        assert started["token"] is not None
        await pilot.press("escape")
        await pilot.pause()
        assert started["token"].cancelled is True


@pytest.mark.asyncio
async def test_escape_mid_stream_stops_stream_no_leak(monkeypatch):
    """ESC mid-stream 之后，TuiEventSink._stream 必须清零（无泄漏的 MarkdownStream）。

    验证根治 finding #1：worker.cancel 硬中断路径下 finally 清理流。
    """
    import asyncio

    async def _mid_stream_run_turn(app, text, **kwargs):
        yield {"event": "on_chat_model_start", "data": {}}
        chunk = SimpleNamespace(content=[{"type": "text", "text": "半", "index": 0}])
        yield {"event": "on_chat_model_stream", "data": {"chunk": chunk}}
        await asyncio.sleep(5)  # 卡在流中间，直到被 cancel

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _mid_stream_run_turn)
    tui_app = AgentTuiApp(_fake_runtime())
    async with tui_app.run_test() as pilot:
        await pilot.press(*"hi")
        await pilot.press("enter")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        # 等待 finally 中的 close_stream 完成（最多 ~1s）
        for _ in range(20):
            if tui_app._sink is not None and tui_app._sink._stream is None:
                break
            await pilot.pause(0.05)
        assert tui_app._sink is not None
        assert tui_app._sink._stream is None, (
            "ESC mid-stream 后仍有残留的 MarkdownStream：后台任务泄漏"
        )
