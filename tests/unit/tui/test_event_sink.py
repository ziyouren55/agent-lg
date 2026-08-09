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


# ---------------------------------------------------------------------------
# Realistic event builders mirroring actual astream_events shapes
#
# Real graph structure (from empirical repro):
#   on_tool_start  outer: parent_ids=[graph_id, tools_id]          run_id=outer_id
#   on_tool_start  inner: parent_ids=[graph_id, tools_id, outer_id] run_id=inner_id
#   on_tool_end    inner: parent_ids=[graph_id, tools_id, outer_id] run_id=inner_id
#   on_tool_end    outer: parent_ids=[graph_id, tools_id]           run_id=outer_id
#
# For plain tools (read_file): inner output=str, outer output=ToolMessage
# For InjectedToolCallId tools (spawn_subagent): inner output=ToolMessage, outer=ToolMessage
# ---------------------------------------------------------------------------

_GRAPH_ID = "graph-run-00"
_TOOLS_ID = "tools-node-00"


def _tool_start_outer(name: str, run_id: str) -> dict:
    """外层 on_tool_start（wrap 层，ToolNode 直接子节点）。"""
    return {
        "event": "on_tool_start",
        "name": name,
        "run_id": run_id,
        "parent_ids": [_GRAPH_ID, _TOOLS_ID],
        "data": {},
    }


def _tool_start_inner(name: str, run_id: str, outer_run_id: str) -> dict:
    """内层 on_tool_start（t.ainvoke 触发的原始工具层，嵌套在外层下）。"""
    return {
        "event": "on_tool_start",
        "name": name,
        "run_id": run_id,
        "parent_ids": [_GRAPH_ID, _TOOLS_ID, outer_run_id],
        "data": {},
    }


def _tool_end_outer_plain(name: str, content: str, run_id: str, tool_call_id: str) -> dict:
    """外层 on_tool_end（plain tool，output=ToolMessage）。"""
    tm = ToolMessage(content=content, tool_call_id=tool_call_id, name=name)
    return {
        "event": "on_tool_end",
        "name": name,
        "run_id": run_id,
        "parent_ids": [_GRAPH_ID, _TOOLS_ID],
        "data": {"output": tm},
    }


def _tool_end_inner_plain(name: str, content: str, run_id: str, outer_run_id: str) -> dict:
    """内层 on_tool_end（plain tool，output=str —— 原始工具返回值）。"""
    return {
        "event": "on_tool_end",
        "name": name,
        "run_id": run_id,
        "parent_ids": [_GRAPH_ID, _TOOLS_ID, outer_run_id],
        "data": {"output": content},
    }


def _tool_end_outer_injected(name: str, content: str, run_id: str, tool_call_id: str) -> dict:
    """外层 on_tool_end（InjectedToolCallId tool，output=ToolMessage）。"""
    tm = ToolMessage(content=content, tool_call_id=tool_call_id, name=name)
    return {
        "event": "on_tool_end",
        "name": name,
        "run_id": run_id,
        "parent_ids": [_GRAPH_ID, _TOOLS_ID],
        "data": {"output": tm},
    }


def _tool_end_inner_injected(
    name: str, content: str, run_id: str, outer_run_id: str, tool_call_id: str
) -> dict:
    """内层 on_tool_end（InjectedToolCallId tool，output=ToolMessage —— spawn_subagent 形态）。

    这是 isinstance(output, ToolMessage) 过滤器会放行的内层事件：
    InjectedToolCallId 工具的内层事件 output 也是 ToolMessage（与外层相同类型），
    只有 parent_ids 能区分。
    """
    tm = ToolMessage(content=content, tool_call_id=tool_call_id, name=name)
    return {
        "event": "on_tool_end",
        "name": name,
        "run_id": run_id,
        "parent_ids": [_GRAPH_ID, _TOOLS_ID, outer_run_id],
        "data": {"output": tm},
    }


# ---------------------------------------------------------------------------
# Fallback-path helpers (no on_tool_start — exercises isinstance fallback)
# ---------------------------------------------------------------------------


def _tool_end_no_start(name: str, content: str, tool_call_id: str = "t1") -> dict:
    """on_tool_end without preceding on_tool_start (exercises fallback path)."""
    tm = ToolMessage(content=content, tool_call_id=tool_call_id, name=name)
    return {"event": "on_tool_end", "name": name, "data": {"output": tm}}


def _tool_end_inner_str_no_start(name: str, content: str) -> dict:
    """内层 on_tool_end (str output)，无 on_tool_start 前驱（fallback path）。"""
    return {"event": "on_tool_end", "name": name, "data": {"output": content}}


# ===========================================================================
# Core stream tests (unchanged)
# ===========================================================================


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
    """无 on_tool_start 前驱时走 fallback path，ToolMessage output → 挂一行。"""
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        await sink.handle(_tool_end_no_start("read_file", "file contents here"))
        await pilot.pause()
        lines = log.query(ToolCallLine)
        assert len(lines) == 1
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
        texts = " ".join(
            str(w.render()) for w in log.children if hasattr(w, "render")
        )
        assert "取消" in texts


# ===========================================================================
# wrap_tool 双发去重测试（parent_ids 路径）
#
# 实测验证（详见 .superpowers/sdd/tui-tool-double-render-fix-report.md）：
#   - plain tool  (read_file): 内层 output=str, 外层 output=ToolMessage
#   - injected id (spawn_subagent): 内层 output=ToolMessage, 外层 output=ToolMessage
#     → isinstance(output, ToolMessage) 两者都通过 → 旧 isinstance 修复漏掉此类工具
#   universal 不变量: 外层 on_tool_start parent_ids_len < 内层 parent_ids_len
#                     内层 parent_ids[-1] == 外层 run_id
# ===========================================================================


@pytest.mark.asyncio
async def test_plain_tool_double_emit_renders_once():
    """plain tool（read_file）双发去重：inner output=str，outer output=ToolMessage → 1 行。"""
    outer_id = "outer-rf-001"
    inner_id = "inner-rf-001"
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        await sink.handle(_start())
        # 实际顺序：outer start → inner start → inner end → outer end
        await sink.handle(_tool_start_outer("read_file", outer_id))
        await sink.handle(_tool_start_inner("read_file", inner_id, outer_id))
        await sink.handle(_tool_end_inner_plain("read_file", "file body", inner_id, outer_id))
        await sink.handle(_tool_end_outer_plain("read_file", "file body", outer_id, "call_001"))
        await pilot.pause()
        lines = log.query(ToolCallLine)
        assert len(lines) == 1, (
            f"plain tool 双发去重：期望 1 行，实际 {len(lines)} 行"
        )
        assert "read_file" in str(lines.first().render())


@pytest.mark.asyncio
async def test_injected_tool_call_id_double_emit_renders_once():
    """spawn_subagent（InjectedToolCallId）双发去重：内外层 output 均为 ToolMessage → 1 行。

    这是旧 isinstance(output, ToolMessage) 修复**无法处理**的场景：
    内层 on_tool_end 的 output 也是 ToolMessage（因为 InjectedToolCallId），
    旧实现会对两者都挂 ToolCallLine。
    parent_ids 方案正确区分两者。
    """
    outer_id = "outer-sa-001"
    inner_id = "inner-sa-001"
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        await sink.handle(_start())
        await sink.handle(_tool_start_outer("spawn_subagent", outer_id))
        await sink.handle(_tool_start_inner("spawn_subagent", inner_id, outer_id))
        # 内外层 output 都是 ToolMessage（InjectedToolCallId 工具的特征）
        await sink.handle(
            _tool_end_inner_injected("spawn_subagent", "result", inner_id, outer_id, "call_sa")
        )
        await sink.handle(
            _tool_end_outer_injected("spawn_subagent", "result", outer_id, "call_sa")
        )
        await pilot.pause()
        lines = log.query(ToolCallLine)
        assert len(lines) == 1, (
            f"InjectedToolCallId 工具双发去重：期望 1 行，实际 {len(lines)} 行\n"
            f"（isinstance 修复无法处理此场景，必须用 parent_ids）"
        )
        assert "spawn_subagent" in str(lines.first().render())


@pytest.mark.asyncio
async def test_two_different_tool_calls_render_separately():
    """同一轮内两个不同工具调用 → 各自挂一个 ToolCallLine（去重不过度压缩）。"""
    outer_rf = "outer-rf-001"
    inner_rf = "inner-rf-001"
    outer_sa = "outer-sa-001"
    inner_sa = "inner-sa-001"
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        await sink.handle(_start())
        # read_file：outer start → inner start → inner end → outer end
        await sink.handle(_tool_start_outer("read_file", outer_rf))
        await sink.handle(_tool_start_inner("read_file", inner_rf, outer_rf))
        await sink.handle(_tool_end_inner_plain("read_file", "body", inner_rf, outer_rf))
        await sink.handle(_tool_end_outer_plain("read_file", "body", outer_rf, "call_001"))
        # spawn_subagent：同上
        await sink.handle(_tool_start_outer("spawn_subagent", outer_sa))
        await sink.handle(_tool_start_inner("spawn_subagent", inner_sa, outer_sa))
        await sink.handle(
            _tool_end_inner_injected("spawn_subagent", "done", inner_sa, outer_sa, "call_002")
        )
        await sink.handle(
            _tool_end_outer_injected("spawn_subagent", "done", outer_sa, "call_002")
        )
        await pilot.pause()
        lines = log.query(ToolCallLine)
        assert len(lines) == 2, (
            f"期望 2 行（两个不同工具调用），实际 {len(lines)} 行"
        )
        rendered = [str(w.render()) for w in lines]
        assert any("read_file" in r for r in rendered)
        assert any("spawn_subagent" in r for r in rendered)


@pytest.mark.asyncio
async def test_same_tool_called_twice_renders_twice():
    """同一工具在同一轮被调用两次 → 两个 ToolCallLine（去重不合并不同调用）。"""
    outer_1 = "outer-rf-001"
    inner_1 = "inner-rf-001"
    outer_2 = "outer-rf-002"
    inner_2 = "inner-rf-002"
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        await sink.handle(_start())
        # 第一次 read_file
        await sink.handle(_tool_start_outer("read_file", outer_1))
        await sink.handle(_tool_start_inner("read_file", inner_1, outer_1))
        await sink.handle(_tool_end_inner_plain("read_file", "body a", inner_1, outer_1))
        await sink.handle(_tool_end_outer_plain("read_file", "body a", outer_1, "call_001"))
        # 第二次 read_file（不同参数、不同 tool_call_id）
        await sink.handle(_tool_start_outer("read_file", outer_2))
        await sink.handle(_tool_start_inner("read_file", inner_2, outer_2))
        await sink.handle(_tool_end_inner_plain("read_file", "body b", inner_2, outer_2))
        await sink.handle(_tool_end_outer_plain("read_file", "body b", outer_2, "call_002"))
        await pilot.pause()
        lines = log.query(ToolCallLine)
        assert len(lines) == 2, (
            f"同一工具两次调用应各自显示：期望 2 行，实际 {len(lines)} 行"
        )


@pytest.mark.asyncio
async def test_inner_only_event_produces_no_line():
    """只收到内层 on_tool_end（str output，有 on_tool_start 前驱）→ 0 行。"""
    outer_id = "outer-rf-001"
    inner_id = "inner-rf-001"
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        await sink.handle(_start())
        await sink.handle(_tool_start_outer("read_file", outer_id))
        await sink.handle(_tool_start_inner("read_file", inner_id, outer_id))
        # 只发内层 end，不发外层 end
        await sink.handle(_tool_end_inner_plain("read_file", "raw", inner_id, outer_id))
        await pilot.pause()
        lines = log.query(ToolCallLine)
        assert len(lines) == 0, (
            f"内层事件不应挂 ToolCallLine，实际得到 {len(lines)} 个"
        )


# ===========================================================================
# Fallback path tests (no on_tool_start, exercises isinstance guard)
# ===========================================================================


@pytest.mark.asyncio
async def test_fallback_no_start_tool_message_renders():
    """无 on_tool_start 前驱（fallback path）：output=ToolMessage → 挂 1 行。"""
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        await sink.handle(_tool_end_no_start("read_file", "some content", "call_001"))
        await pilot.pause()
        lines = log.query(ToolCallLine)
        assert len(lines) == 1


@pytest.mark.asyncio
async def test_fallback_no_start_str_output_no_line():
    """无 on_tool_start 前驱（fallback path）：output=str（内层特征）→ 0 行。"""
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        await sink.handle(_tool_end_inner_str_no_start("read_file", "raw string output"))
        await pilot.pause()
        lines = log.query(ToolCallLine)
        assert len(lines) == 0, (
            f"fallback: str output 不应挂 ToolCallLine，实际得到 {len(lines)} 个"
        )


# ===========================================================================
# Debug mode tests (Task 4)
# ===========================================================================


def _thinking_chunk(text_part: str, thinking_part: str) -> dict:
    """on_chat_model_stream with both text and thinking blocks."""
    from types import SimpleNamespace
    chunk = SimpleNamespace(content=[
        {"type": "text", "text": text_part, "index": 0},
        {"type": "thinking", "thinking": thinking_part, "index": 1},
    ])
    return {"event": "on_chat_model_stream", "data": {"chunk": chunk}}


def _thinking_only_chunk(thinking_part: str) -> dict:
    """on_chat_model_stream with only a thinking block (no text)."""
    from types import SimpleNamespace
    chunk = SimpleNamespace(content=[
        {"type": "thinking", "thinking": thinking_part, "index": 0},
    ])
    return {"event": "on_chat_model_stream", "data": {"chunk": chunk}}


@pytest.mark.asyncio
async def test_debug_off_skips_thinking():
    """debug 默认 off：含 thinking 块的 stream → 不挂 thinking widget，无 thinking 文本。"""
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        assert sink._debug is False

        await sink.handle(_start())
        await sink.handle(_thinking_chunk("答案", "这是内心独白"))
        await sink.handle(_end())
        await pilot.pause()

        # Only the answer Markdown widget; no thinking widget
        md_widgets = log.query(Markdown)
        assert len(md_widgets) == 1
        md = md_widgets.first()
        rendered_src = getattr(md, "_markdown", "") or ""
        assert "这是内心独白" not in rendered_src
        assert sink._thinking_buf == []


@pytest.mark.asyncio
async def test_debug_on_includes_thinking_as_separate_widget():
    """debug on 时：thinking 以独立 Markdown widget 挂载（不进答案流）。

    回归测试：模拟真实 streaming 路径——thinking 以多个小碎片 delta 到达，
    turn 结束后 flush 应重组为一个完整 blockquote 块，不是每 delta 一行的楼梯。
    """
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        sink.set_debug(True)
        assert sink._debug is True

        await sink.handle(_start())
        await sink.handle(_text_chunk("答案"))
        # Feed multiple small thinking fragments (simulating real streaming fragmentation)
        await sink.handle(_thinking_only_chunk("这是"))
        await sink.handle(_thinking_only_chunk("内心"))
        await sink.handle(_thinking_only_chunk("独白"))
        await sink.handle(_thinking_only_chunk("，分段到达"))
        await sink.handle(_end())
        await pilot.pause()

        md_widgets = log.query(Markdown)
        # Expect 2 Markdown widgets: answer + thinking
        assert len(md_widgets) == 2, (
            f"debug on: expected 2 Markdown widgets (answer + thinking), got {len(md_widgets)}"
        )
        # All thinking fragments must appear in the mounted thinking widget
        all_sources = [getattr(w, "_markdown", "") or "" for w in md_widgets]
        thinking_src = "\n".join(all_sources)
        for fragment in ("这是", "内心", "独白", "分段到达"):
            assert fragment in thinking_src, (
                f"thinking fragment {fragment!r} missing from widget sources: {all_sources}"
            )
        # Thinking must NOT be in the answer stream (first widget)
        answer_src = getattr(md_widgets.first(), "_markdown", "") or ""
        assert "这是" not in answer_src, "thinking must not bleed into the answer stream"
        # Buffer must be cleared after flush
        assert sink._thinking_buf == []


@pytest.mark.asyncio
async def test_set_debug_toggle():
    """set_debug 正确切换 _debug 状态。"""
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        assert sink._debug is False
        sink.set_debug(True)
        assert sink._debug is True
        sink.set_debug(False)
        assert sink._debug is False


@pytest.mark.asyncio
async def test_debug_on_tool_line_not_truncated():
    """debug on 时，tool output 超过 80 字符不截断。"""
    long_content = "x" * 200
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        sink.set_debug(True)

        await sink.handle(_tool_end_no_start("read_file", long_content))
        await pilot.pause()

        lines = log.query(ToolCallLine)
        assert len(lines) == 1
        # ToolCallLine stores summary; access via render or internal attr
        line = lines.first()
        rendered = str(line.render())
        # The summary should contain more than 80 chars of 'x'
        assert "x" * 81 in rendered


@pytest.mark.asyncio
async def test_debug_off_tool_line_truncated():
    """debug off（默认）时，tool output 超过 80 字符被截断。"""
    long_content = "x" * 200
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        sink = TuiEventSink(log)
        # debug is off by default

        await sink.handle(_tool_end_no_start("read_file", long_content))
        await pilot.pause()

        lines = log.query(ToolCallLine)
        assert len(lines) == 1
        line = lines.first()
        rendered = str(line.render())
        # With truncation at 80, we should NOT have 81 consecutive x's
        assert "x" * 81 not in rendered
