"""TuiEventSink 测试：喂真实形状 astream_events dict → 断言会话区 widget 序列。

不 mock sink 本身（喂真事件 dict）——对齐老 REPL test_stream_render 做法。
"""

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Markdown

from agent_lg.tui.event_sink import TuiEventSink
from agent_lg.tui.widgets import ToolCallLine


class _Harness(App):
    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="log")


def _start() -> dict:
    return {"event": "on_chat_model_start", "data": {}}


def _text_chunk(text: str) -> dict:
    chunk = SimpleNamespace(content=[{"type": "text", "text": text, "index": 0}])
    return {"event": "on_chat_model_stream", "data": {"chunk": chunk}}


def _end() -> dict:
    return {"event": "on_chat_model_end", "data": {"output": AIMessage(content="ok")}}


def _tool_end(name: str, content: str) -> dict:
    tm = ToolMessage(content=content, tool_call_id="t1", name=name)
    return {"event": "on_tool_end", "name": name, "data": {"output": tm}}


@pytest.mark.asyncio
async def test_stream_mounts_markdown_and_stops():
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        await sink.handle(_start())
        await pilot.pause()
        # start 后会话区挂了一个 Markdown widget
        assert len(log.query(Markdown)) == 1
        assert sink._stream is not None
        await sink.handle(_text_chunk("你好"))
        await sink.handle(_end())
        await pilot.pause()
        # end 后流停、状态清空
        assert sink._stream is None


@pytest.mark.asyncio
async def test_tool_end_mounts_tool_call_line():
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        await sink.handle(_tool_end("read_file", "file contents here"))
        await pilot.pause()
        lines = log.query(ToolCallLine)
        assert len(lines) == 1
        # CORRECTION: Static has no .renderable; use str(w.render()) instead
        assert "read_file" in str(lines.first().render())


@pytest.mark.asyncio
async def test_cancelled_stops_stream_and_shows_notice():
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        await sink.handle(_start())
        await sink.handle(_text_chunk("生成一半"))
        await sink.handle({"event": "on_cancelled", "data": {"reason": "user_interrupt"}})
        await pilot.pause()
        assert sink._stream is None
        # 会话区出现了"取消"提示（任一 widget 文本含"取消"）
        # CORRECTION: Static has no .renderable attribute; use str(w.render()) instead.
        # hasattr(w, "render") guards against widgets that don't implement render().
        texts = " ".join(
            str(w.render()) for w in log.children if hasattr(w, "render")
        )
        assert "取消" in texts
