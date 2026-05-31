"""PanelRenderer 行为测试：

只测 _dispatch / _render_ai / _render_tool 三个分发函数对事件的解读，
不测 Rich 字符级渲染（那是 Rich 的事）。Panel 标题里包含 step 号 + 类型。
"""

from __future__ import annotations

import io
from io import StringIO
from typing import AsyncIterator

from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console
from rich.console import Console as RichConsole
from rich.markdown import Markdown
from rich.panel import Panel

from agent_lg.cli.render import PanelRenderer


def _ai_with_tool_calls(content: str = "", tool_calls: list[dict] | None = None) -> AIMessage:
    return AIMessage(content=content, tool_calls=tool_calls or [])


def _tc(name: str, args: dict, tc_id: str) -> dict:
    return {"name": name, "args": args, "id": tc_id, "type": "tool_call"}


def _make_renderer() -> PanelRenderer:
    return PanelRenderer(Console())


def test_render_chat_model_end_with_only_content_emits_answer_panel() -> None:
    r = _make_renderer()
    event = {
        "event": "on_chat_model_end",
        "data": {"output": _ai_with_tool_calls(content="final answer")},
    }
    panels = r._dispatch(event)
    assert len(panels) == 1
    assert isinstance(panels[0], Panel)
    assert "answer" in str(panels[0].title)
    # answer panel 用 green border
    assert panels[0].border_style == r.ANSWER_BORDER
    assert r.step == 1


def test_render_chat_model_end_with_content_and_tool_calls_emits_thinking_plus_call() -> None:
    r = _make_renderer()
    event = {
        "event": "on_chat_model_end",
        "data": {"output": _ai_with_tool_calls(
            content="thinking out loud",
            tool_calls=[_tc("read_file", {"path": "x.md"}, "tc1")],
        )},
    }
    panels = r._dispatch(event)
    assert len(panels) == 2
    assert "thinking" in str(panels[0].title)
    assert "tool_call read_file" in str(panels[1].title)


def test_render_tool_end_emits_tool_result_panel() -> None:
    r = _make_renderer()
    # step 必须 >0 才能在标题里写出来；render_tool 不自增 step
    r.step = 1
    event = {
        "event": "on_tool_end",
        "data": {"output": ToolMessage(content="hello world", tool_call_id="tc1")},
    }
    panels = r._dispatch(event)
    assert len(panels) == 1
    assert "tool_result" in str(panels[0].title)


def test_render_step_increments_per_chat_model_end() -> None:
    r = _make_renderer()
    e = {
        "event": "on_chat_model_end",
        "data": {"output": _ai_with_tool_calls(content="x")},
    }
    r._dispatch(e)
    r._dispatch(e)
    assert r.step == 2


def test_render_ignores_unknown_events() -> None:
    r = _make_renderer()
    assert r._dispatch({"event": "on_chain_start", "data": {}}) == []
    assert r._dispatch({"event": "on_llm_new_token", "data": {}}) == []


async def test_render_consumes_async_event_stream() -> None:
    """端到端：render() 把异步事件流喂给 _dispatch、并打印到 console。
    我们只验"没崩"+"step 自增"，输出内容不 assert（Rich 字符级是 Rich 的事）。
    """
    r = _make_renderer()

    async def fake_events() -> AsyncIterator[dict]:
        yield {
            "event": "on_chat_model_end",
            "data": {"output": _ai_with_tool_calls(content="a")},
        }
        yield {
            "event": "on_chat_model_end",
            "data": {"output": _ai_with_tool_calls(content="b")},
        }

    await r.render(fake_events())
    assert r.step == 2


def _make_renderer_with_console(force_terminal: bool = True) -> tuple[PanelRenderer, io.StringIO]:
    """造一个把输出收到 StringIO 的 renderer，便于断言。

    force_terminal 控制 Rich 是否当作 TTY 渲染（影响 ANSI 序列）。
    """
    buf = io.StringIO()
    console = RichConsole(file=buf, force_terminal=force_terminal, width=120)
    return PanelRenderer(console), buf


def test_task_write_tool_message_renders_with_cyan_panel() -> None:
    """task_write 事件经 _dispatch 出青色面板（routing 验证）。"""
    r, _ = _make_renderer_with_console()
    r.step = 1
    event = {
        "event": "on_tool_end",
        "data": {
            "name": "task_write",
            "output": ToolMessage(
                content="📋 任务清单（共 2 项）\n[▶] 1. a  ← 进行中\n[ ] 2. b",
                tool_call_id="tc1",
                name="task_write",
            ),
        },
    }
    panels = r._dispatch(event)
    assert len(panels) == 1
    assert "任务清单" in str(panels[0].title)


def test_non_task_write_tool_message_still_renders_yellow_panel() -> None:
    """回归保护：其他工具走原来的 tool_result 黄色面板。"""
    r = _make_renderer()
    r.step = 1
    event = {
        "event": "on_tool_end",
        "data": {
            "name": "read_file",
            "output": ToolMessage(content="hi", tool_call_id="tc1", name="read_file"),
        },
    }
    panels = r._dispatch(event)
    assert len(panels) == 1
    assert "tool_result" in str(panels[0].title)


def test_task_write_routes_via_top_level_event_name() -> None:
    """回归保护：LangGraph astream_events v2 把工具名放顶层 event["name"]，
    不放 data["name"]。早期实现误读 data["name"] 导致 task_write 永远走
    通用黄色面板——这条断言钉死真实事件形状。"""
    r = _make_renderer()
    r.step = 1
    event = {
        "event": "on_tool_end",
        "name": "task_write",
        "data": {
            "output": ToolMessage(
                content="📋 任务清单（共 1 项）\n[ ] 1. x",
                tool_call_id="tc1",
            ),
        },
    }
    panels = r._dispatch(event)
    assert len(panels) == 1
    assert "任务清单" in str(panels[0].title)


def test_task_write_routes_via_tool_message_name_fallback() -> None:
    """回归保护：当顶层 event["name"] 缺失，用 ToolMessage.name 兜底。"""
    r = _make_renderer()
    r.step = 1
    event = {
        "event": "on_tool_end",
        "data": {
            "output": ToolMessage(
                content="📋 任务清单（共 1 项）\n[ ] 1. x",
                tool_call_id="tc1",
                name="task_write",
            ),
        },
    }
    panels = r._dispatch(event)
    assert len(panels) == 1
    assert "任务清单" in str(panels[0].title)


async def test_first_task_write_starts_live() -> None:
    """第一次遇到 task_write ToolMessage 时，启动 Live 持有面板。"""
    out = StringIO()
    console = Console(file=out, force_terminal=True, no_color=True)
    renderer = PanelRenderer(console)

    tool_msg = ToolMessage(
        content="清单 v1",
        tool_call_id="x",
        name="task_write",
    )
    event = {
        "event": "on_tool_end",
        "name": "task_write",
        "data": {"output": tool_msg},
    }

    async def stream() -> AsyncIterator[dict]:
        yield event

    await renderer.render(stream())
    assert renderer._task_live is not None
    # 收尾防止 Live 残留影响后续测试
    await renderer.finalize()


async def test_second_task_write_updates_live_in_place() -> None:
    """同一 turn 内多次 task_write：复用同一个 Live，update 而非新建。"""
    out = StringIO()
    console = Console(file=out, force_terminal=True, no_color=True)
    renderer = PanelRenderer(console)

    def make_event(content: str) -> dict:
        return {
            "event": "on_tool_end",
            "name": "task_write",
            "data": {"output": ToolMessage(
                content=content, tool_call_id="x", name="task_write",
            )},
        }

    async def stream() -> AsyncIterator[dict]:
        yield make_event("清单 v1")
        yield make_event("清单 v2")

    await renderer.render(stream())
    assert renderer._task_live is not None
    # 注：内容更新断言依赖 rich.live 内部 API，这里只断言 live 句柄稳定持有
    await renderer.finalize()


async def test_finalize_stops_task_live_and_clears_handle() -> None:
    """finalize 后 _task_live 清成 None。"""
    console = Console(file=StringIO(), force_terminal=True, no_color=True)
    renderer = PanelRenderer(console)

    tool_msg = ToolMessage(content="x", tool_call_id="y", name="task_write")

    async def stream() -> AsyncIterator[dict]:
        yield {"event": "on_tool_end", "name": "task_write", "data": {"output": tool_msg}}

    await renderer.render(stream())
    assert renderer._task_live is not None

    await renderer.finalize()
    assert renderer._task_live is None


async def test_finalize_without_task_live_only_prints_separator() -> None:
    """没起过 Live 的 turn，finalize 仅打分隔线。"""
    out = StringIO()
    console = Console(file=out, force_terminal=False, no_color=True)
    renderer = PanelRenderer(console)
    await renderer.finalize()
    assert "─" in out.getvalue()


async def test_finalize_resets_for_next_turn() -> None:
    """finalize 后 step 不动，但 _task_live 清掉，下轮可以重新起。"""
    console = Console(file=StringIO(), force_terminal=True, no_color=True)
    renderer = PanelRenderer(console)

    tool_msg = ToolMessage(content="t1", tool_call_id="a", name="task_write")

    async def stream1() -> AsyncIterator[dict]:
        yield {"event": "on_tool_end", "name": "task_write", "data": {"output": tool_msg}}

    await renderer.render(stream1())
    await renderer.finalize()
    assert renderer._task_live is None

    tool_msg2 = ToolMessage(content="t2", tool_call_id="b", name="task_write")

    async def stream2() -> AsyncIterator[dict]:
        yield {"event": "on_tool_end", "name": "task_write", "data": {"output": tool_msg2}}

    await renderer.render(stream2())
    assert renderer._task_live is not None  # 第二轮重新起
    await renderer.finalize()


def test_answer_panel_renders_markdown_with_code_block() -> None:
    """answer panel 内容是 Markdown 实例（不是裸 str）。"""
    out = StringIO()
    console = Console(file=out, force_terminal=False, no_color=True)
    renderer = PanelRenderer(console)

    ai = AIMessage(content="这是 `code`")
    panels = renderer._render_ai(ai)
    assert len(panels) == 1
    panel = panels[0]
    assert isinstance(panel, Panel)
    assert isinstance(panel.renderable, Markdown)


def test_renderer_dispatches_reflection_event_in_debug() -> None:
    r, _ = _make_renderer_with_console(force_terminal=True)
    r.debug = True
    r.step = 5
    event = {
        "event": "on_chain_end",
        "name": "reflect",
        "data": {
            "output": {
                "reflection_events": [
                    {
                        "judgment": "stuck",
                        "reasoning": "工具反复失败",
                        "suggested_action": "inject_hint",
                        "hint_message": "改用 glob_search",
                        "triggered_by": "consecutive_tool_failures",
                    }
                ]
            }
        },
    }
    panels = r._dispatch(event)
    assert len(panels) == 1
    assert "reflection" in str(panels[0].title)


def test_renderer_skips_reflection_in_non_debug() -> None:
    r, _ = _make_renderer_with_console(force_terminal=True)
    r.debug = False
    event = {
        "event": "on_chain_end",
        "name": "reflect",
        "data": {
            "output": {
                "reflection_events": [
                    {
                        "judgment": "stuck",
                        "reasoning": "x",
                        "suggested_action": "continue",
                        "hint_message": None,
                        "triggered_by": "near_recursion_limit",
                    }
                ]
            }
        },
    }
    panels = r._dispatch(event)
    assert panels == []


def test_renderer_reflection_panel_includes_hint_when_present() -> None:
    r, buf = _make_renderer_with_console(force_terminal=False)
    r.debug = True
    r.step = 3
    event = {
        "event": "on_chain_end",
        "name": "reflect",
        "data": {
            "output": {
                "reflection_events": [
                    {
                        "judgment": "stuck",
                        "reasoning": "x",
                        "suggested_action": "inject_hint",
                        "hint_message": "改用 glob_search 找文件",
                        "triggered_by": "consecutive_tool_failures",
                    }
                ]
            }
        },
    }
    panels = r._dispatch(event)
    r.console.print(panels[0])
    out = buf.getvalue()
    assert "改用 glob_search 找文件" in out
