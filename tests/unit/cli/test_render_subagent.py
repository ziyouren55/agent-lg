"""PanelRenderer subagent 事件分流单测(Phase 2B §2.8, 非 debug 分支)。

executor 通过 adispatch_custom_event("subagent_event", ...) 外发事件,
LangChain 包成 {"event": "on_custom_event", "name": "subagent_event", "data": {...}}
流到 renderer。本文件测非 debug 模式(默认单行摘要)。

debug 模式 = Task 7,不在本文件覆盖。
"""

from __future__ import annotations

from io import StringIO

from rich.console import Console

from agent_lg.cli.render import PanelRenderer


def _make_renderer(debug: bool = False) -> tuple[PanelRenderer, Console]:
    """构造 non-color / force-terminal console 便于抓输出。"""
    console = Console(
        file=StringIO(),
        force_terminal=True,
        no_color=True,
        width=120,
    )
    renderer = PanelRenderer(console, debug=debug)
    return renderer, console


def _custom_event(phase: str, **data: object) -> dict:
    """构造 LangChain custom event 形态。"""
    return {
        "event": "on_custom_event",
        "name": "subagent_event",
        "data": {"phase": phase, **data},
    }


def test_subagent_start_renders_single_line() -> None:
    """phase=start 输出单行 `▸ [researcher] running...`。"""
    renderer, console = _make_renderer(debug=False)
    ev = _custom_event(
        "start",
        task_id="abc12345",
        agent_name="researcher",
        prompt="研究 X",
    )
    renderables = renderer._dispatch(ev)
    for r in renderables:
        console.print(r)
    out = console.file.getvalue()
    # 关键内容:agent_name + "running"
    assert "researcher" in out
    assert "running" in out.lower()
    # 单行样式:非 Panel 大框(输出应短)
    assert out.count("\n") <= 2


def test_subagent_end_renders_single_line_with_stats() -> None:
    """phase=end 输出 `▸ [researcher] N steps, Ts` 单行。"""
    renderer, console = _make_renderer(debug=False)
    ev = _custom_event(
        "end",
        task_id="abc12345",
        agent_name="researcher",
        status="completed",
        steps=12,
        tools=["web_search", "read_file"],
        duration_sec=4.2,
    )
    renderables = renderer._dispatch(ev)
    for r in renderables:
        console.print(r)
    out = console.file.getvalue()
    assert "researcher" in out
    assert "12" in out  # steps
    # duration 允许 4.2 / 4.20 / 4.2s 等表述
    assert "4.2" in out or "4.20" in out
    assert out.count("\n") <= 2


def test_subagent_inner_tool_start_renders_arrow_line() -> None:
    """phase=inner + inner.event=on_tool_start 输出 `↳ <tool>` 单行。"""
    renderer, console = _make_renderer(debug=False)
    ev = _custom_event(
        "inner",
        task_id="abc12345",
        agent_name="researcher",
        inner={"event": "on_tool_start", "name": "web_search"},
    )
    renderables = renderer._dispatch(ev)
    for r in renderables:
        console.print(r)
    out = console.file.getvalue()
    assert "web_search" in out
    # 单行输出
    assert out.count("\n") <= 2


def test_subagent_inner_non_tool_event_ignored_non_debug() -> None:
    """phase=inner + inner.event=on_chat_model_end(非 tool_start) 非 debug 应忽略。"""
    renderer, console = _make_renderer(debug=False)
    ev = _custom_event(
        "inner",
        task_id="abc12345",
        agent_name="researcher",
        inner={"event": "on_chat_model_end", "data": {"output": "..."}},
    )
    renderables = renderer._dispatch(ev)
    # 非 debug 只显 on_tool_start; 其他 inner event 应返空
    assert renderables == []


def test_subagent_non_subagent_event_name_ignored() -> None:
    """on_custom_event 但 name 不是 subagent_event 应忽略(未来其他 custom event)。"""
    renderer, console = _make_renderer(debug=False)
    ev = {
        "event": "on_custom_event",
        "name": "some_other_event",
        "data": {"phase": "start"},
    }
    renderables = renderer._dispatch(ev)
    assert renderables == []


def test_subagent_end_status_error_shows_error_marker() -> None:
    """phase=end + status=error 单行应含"error"/"❌"/"错误" 某类 marker。"""
    renderer, console = _make_renderer(debug=False)
    ev = _custom_event(
        "end",
        task_id="abc12345",
        agent_name="researcher",
        status="error",
        steps=3,
        tools=[],
        duration_sec=1.0,
    )
    renderables = renderer._dispatch(ev)
    for r in renderables:
        console.print(r)
    out = console.file.getvalue()
    # 允许多种 marker 措辞,只要能让用户看到"这次是失败结束"
    assert (
        "error" in out.lower()
        or "❌" in out
        or "错误" in out
        or "失败" in out
    ), f"end status=error 应含错误 marker, 实际: {out!r}"


# ─────────────────────────────────────────────────────────────
# debug 分支测(Task 7)
# ─────────────────────────────────────────────────────────────


def test_subagent_inner_chat_model_end_expands_with_prefix_debug() -> None:
    """debug 模式下 phase=inner + inner.event=on_chat_model_end 应完整展开,
    含 [subagent:<task_id>] 前缀。
    """
    renderer, console = _make_renderer(debug=True)
    from langchain_core.messages import AIMessage
    ev = _custom_event(
        "inner",
        task_id="abc12345",
        agent_name="researcher",
        inner={
            "event": "on_chat_model_end",
            "data": {"output": AIMessage(content="子 LLM 思考的答案")},
        },
    )
    renderables = renderer._dispatch(ev)
    for r in renderables:
        console.print(r)
    out = console.file.getvalue()
    # 展开的内容出现
    assert "子 LLM 思考的答案" in out
    # 前缀出现
    assert "subagent:abc12345" in out or "abc12345" in out


def test_subagent_inner_tool_end_expands_with_prefix_debug() -> None:
    """debug 模式下 phase=inner + inner.event=on_tool_end 应完整展开,含前缀。"""
    renderer, console = _make_renderer(debug=True)
    from langchain_core.messages import ToolMessage
    ev = _custom_event(
        "inner",
        task_id="abc12345",
        agent_name="researcher",
        inner={
            "event": "on_tool_end",
            "name": "web_search",
            "data": {"output": ToolMessage(content="搜索结果", tool_call_id="tc1")},
        },
    )
    renderables = renderer._dispatch(ev)
    for r in renderables:
        console.print(r)
    out = console.file.getvalue()
    # 展开的 tool 内容
    assert "搜索结果" in out
    # 前缀
    assert "abc12345" in out


def test_subagent_inner_tool_start_debug_shows_arrow_line() -> None:
    """debug 模式下 phase=inner + on_tool_start 仍显 ↳ 箭头单行(与非 debug 一致,不重复展开)。

    on_tool_start 本身在主 turn 里也**不展开**(_dispatch 里 on_tool_start 未处理),
    subagent debug 模式沿用 non-debug 的 ↳ 箭头简化输出即可。
    """
    renderer, console = _make_renderer(debug=True)
    ev = _custom_event(
        "inner",
        task_id="abc12345",
        agent_name="researcher",
        inner={"event": "on_tool_start", "name": "web_search"},
    )
    renderables = renderer._dispatch(ev)
    for r in renderables:
        console.print(r)
    out = console.file.getvalue()
    assert "web_search" in out


def test_subagent_start_end_same_in_debug() -> None:
    """debug 模式 phase=start/end 与非 debug 一致(单行摘要不变)。"""
    renderer_debug, console_debug = _make_renderer(debug=True)
    renderer_nodebug, console_nodebug = _make_renderer(debug=False)

    ev_start = _custom_event("start", task_id="tid", agent_name="researcher", prompt="任务")

    for r in renderer_debug._dispatch(ev_start):
        console_debug.print(r)
    for r in renderer_nodebug._dispatch(ev_start):
        console_nodebug.print(r)

    # 两模式 start 输出相同结构(都单行,都有 researcher / running)
    assert "researcher" in console_debug.file.getvalue()
    assert "running" in console_debug.file.getvalue().lower()
    # 单行(no more than 2 newlines)
    assert console_debug.file.getvalue().count("\n") <= 2
