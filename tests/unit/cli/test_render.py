"""PanelRenderer 行为测试：

只测 _dispatch / _render_ai / _render_tool 三个分发函数对事件的解读，
不测 Rich 字符级渲染（那是 Rich 的事）。Panel 标题里包含 step 号 + 类型。
"""

from __future__ import annotations

from typing import AsyncIterator

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console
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
