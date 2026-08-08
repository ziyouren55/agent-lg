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


def _tool_end(name: str, content: str, tool_call_id: str = "t1") -> dict:
    """外层 on_tool_end（wrap_tool 包装层）：output 是 ToolMessage。"""
    tm = ToolMessage(content=content, tool_call_id=tool_call_id, name=name)
    return {"event": "on_tool_end", "name": name, "data": {"output": tm}}


def _tool_end_inner(name: str, content: str) -> dict:
    """内层 on_tool_end（wrap_tool 内 t.ainvoke 触发的原始工具运行）。

    wrap_tool._runner 调 t.ainvoke → 产生第 2 个 on_tool_end，output 为 str
    而非 ToolMessage（无 tool_call_id）。这是 TUI 应过滤掉的双发事件。
    实际观测 run_id 与外层不同，output 是 str 类型。
    """
    return {"event": "on_tool_end", "name": name, "data": {"output": content}}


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


# ---------------------------------------------------------------------------
# wrap_tool 双发去重测试
# ---------------------------------------------------------------------------
# wrap_tool._runner 内调 t.ainvoke 会产生第 2 个 on_tool_end（output 为 str）。
# sink 应只对 output 为 ToolMessage（有 tool_call_id）的事件挂 ToolCallLine。
# 详情见 mydocs/problems/2026-07-09-wrap-tool-double-emit-in-subagent.md。


@pytest.mark.asyncio
async def test_double_emit_only_renders_once():
    """同一逻辑工具调用产生两条 on_tool_end（wrap_tool 双发）→ 只挂一个 ToolCallLine。

    内层事件（_tool_end_inner）output 为 str，无 tool_call_id；
    外层事件（_tool_end）output 为 ToolMessage，有 tool_call_id。
    只有外层才应触发 ToolCallLine 挂载。
    """
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        # 内层事件先到（实际观测顺序），外层后到
        await sink.handle(_tool_end_inner("read_file", "Contents of /tmp/a.txt"))
        await sink.handle(_tool_end("read_file", "Contents of /tmp/a.txt", tool_call_id="call_001"))
        await pilot.pause()
        lines = log.query(ToolCallLine)
        assert len(lines) == 1, (
            f"期望 1 个 ToolCallLine（双发去重），实际得到 {len(lines)} 个"
        )
        assert "read_file" in str(lines.first().render())


@pytest.mark.asyncio
async def test_two_different_tool_calls_render_separately():
    """同一轮内两个不同工具调用 → 各自挂一个 ToolCallLine（去重不过度压缩）。"""
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        # read_file：内层 + 外层
        await sink.handle(_tool_end_inner("read_file", "Contents of /tmp/a.txt"))
        await sink.handle(_tool_end("read_file", "Contents of /tmp/a.txt", tool_call_id="call_001"))
        # write_file：内层 + 外层
        await sink.handle(_tool_end_inner("write_file", "ok"))
        await sink.handle(_tool_end("write_file", "ok", tool_call_id="call_002"))
        await pilot.pause()
        lines = log.query(ToolCallLine)
        assert len(lines) == 2, (
            f"期望 2 个 ToolCallLine（两次不同工具调用），实际得到 {len(lines)} 个"
        )
        rendered = [str(w.render()) for w in lines]
        assert any("read_file" in r for r in rendered)
        assert any("write_file" in r for r in rendered)


@pytest.mark.asyncio
async def test_inner_only_event_produces_no_line():
    """若只收到内层 on_tool_end（output 为 str），不挂任何 ToolCallLine。"""
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        await sink.handle(_tool_end_inner("read_file", "raw string output"))
        await pilot.pause()
        lines = log.query(ToolCallLine)
        assert len(lines) == 0, (
            f"内层事件不应挂 ToolCallLine，实际得到 {len(lines)} 个"
        )
