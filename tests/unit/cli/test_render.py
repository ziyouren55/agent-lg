"""PanelRenderer 行为测试：

只测 _dispatch / _render_ai / _render_tool 三个分发函数对事件的解读，
不测 Rich 字符级渲染（那是 Rich 的事）。Panel 标题里包含 step 号 + 类型。
"""

from __future__ import annotations

import io
from typing import AsyncIterator

from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console
from rich.console import Console as RichConsole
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
    r, buf = _make_renderer_with_console()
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


async def test_finalize_in_tty_clears_task_write_panels_and_prints_separator() -> None:
    """TTY 下 finalize 折叠本轮 task_write 面板并打分隔线。"""
    r, buf = _make_renderer_with_console(force_terminal=True)
    # 走完一个 task_write 渲染流程，让 renderer 记住面板高度
    event = {
        "event": "on_tool_end",
        "data": {
            "name": "task_write",
            "output": ToolMessage(
                content="📋 任务清单（共 1 项）\n[ ] 1. x",
                tool_call_id="tc1",
                name="task_write",
            ),
        },
    }
    r.step = 1
    for panel in r._dispatch(event):
        r._print_and_track(event, panel)
    await r.finalize()
    out = buf.getvalue()
    # ANSI 清行序列（CSI nA cursor up + CSI 2K erase line）应出现
    assert "\x1b[" in out
    # 分隔线出现在末尾
    assert "─" in out


async def test_finalize_in_non_tty_only_prints_separator() -> None:
    """非 TTY 下 finalize 不发 ANSI，仅打分隔线。"""
    r, buf = _make_renderer_with_console(force_terminal=False)
    event = {
        "event": "on_tool_end",
        "data": {
            "name": "task_write",
            "output": ToolMessage(
                content="📋 任务清单（共 1 项）\n[ ] 1. x",
                tool_call_id="tc1",
                name="task_write",
            ),
        },
    }
    r.step = 1
    for panel in r._dispatch(event):
        r._print_and_track(event, panel)
    await r.finalize()
    out = buf.getvalue()
    # 非 TTY：cursor up 序列不应出现
    assert "\x1b[1A" not in out and "\x1b[2A" not in out
    assert "─" in out


async def test_finalize_without_task_write_panels_only_prints_separator() -> None:
    """本轮没有过 task_write 面板时，finalize 仅打分隔线。"""
    r, buf = _make_renderer_with_console(force_terminal=True)
    await r.finalize()
    out = buf.getvalue()
    assert "─" in out
    # 没有任何 panel 渲染过，不应有 cursor up
    assert "\x1b[1A" not in out


async def test_finalize_resets_state_for_next_turn() -> None:
    """finalize 后再渲染下一轮 task_write 面板，记录是从零开始的。"""
    r, _ = _make_renderer_with_console(force_terminal=True)
    event = {
        "event": "on_tool_end",
        "data": {
            "name": "task_write",
            "output": ToolMessage(
                content="📋 任务清单（共 1 项）\n[ ] 1. x",
                tool_call_id="tc1",
                name="task_write",
            ),
        },
    }
    r.step = 1
    for panel in r._dispatch(event):
        r._print_and_track(event, panel)
    await r.finalize()
    # 再走一轮
    r.step = 2
    for panel in r._dispatch(event):
        r._print_and_track(event, panel)
    # finalize 应该把上一轮记录清空，本轮只记录了 1 个面板
    assert len(r._task_write_panel_lines) == 1
    assert r._task_write_panel_lines[0] > 0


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
