"""渲染层：消费 LangGraph astream_events v2 的事件，按 step 分组打印 Rich Panel。

Renderer 是 Protocol（结构化子类），不是 ABC——具体实现只需匹配签名即可。
PanelRenderer 是默认实现：on_chat_model_end + on_tool_end 两类事件。
"""

from __future__ import annotations

import json
from typing import AsyncIterator, Callable, Protocol

from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console
from rich.panel import Panel


class Renderer(Protocol):
    async def render(self, events: AsyncIterator[dict]) -> None:
        """消费 astream_events v2 的事件流，按需打印到 console。"""
        ...


RendererFactory = Callable[[], Renderer]


class PanelRenderer:
    """把 ReAct 一轮的事件拆成 thinking / tool_call / tool_result / answer 四种 Panel。

    step 计数器累在实例上，跨 turn 单调递增；REPL 切 thread_id 时由 REPL
    通过 renderer_factory() 换实例自然归零。
    """

    THINKING_BORDER = "dim"
    TOOL_CALL_BORDER = "blue"
    TOOL_RESULT_BORDER = "yellow"
    ANSWER_BORDER = "green"

    def __init__(self, console: Console) -> None:
        self.console = console
        self.step = 0

    async def render(self, events: AsyncIterator[dict]) -> None:
        async for event in events:
            for panel in self._dispatch(event):
                self.console.print(panel)

    def _dispatch(self, event: dict) -> list[Panel]:
        kind = event.get("event")
        if kind == "on_chat_model_end":
            self.step += 1
            return self._render_ai(event["data"]["output"])
        if kind == "on_tool_end":
            return self._render_tool(event["data"]["output"])
        return []

    def _render_ai(self, msg: AIMessage) -> list[Panel]:
        panels: list[Panel] = []
        has_content = bool(msg.content)
        has_tool_calls = bool(msg.tool_calls)

        if has_content and has_tool_calls:
            panels.append(Panel(
                str(msg.content),
                title=f"step {self.step} · thinking",
                border_style=self.THINKING_BORDER,
            ))
        if has_tool_calls:
            for tc in msg.tool_calls:
                panels.append(Panel(
                    self._format_args(tc.get("args", {})),
                    title=f"step {self.step} · tool_call {tc.get('name', '?')}",
                    border_style=self.TOOL_CALL_BORDER,
                ))
        elif has_content:
            panels.append(Panel(
                str(msg.content),
                title=f"step {self.step} · answer",
                border_style=self.ANSWER_BORDER,
            ))
        return panels

    def _render_tool(self, msg: ToolMessage) -> list[Panel]:
        return [Panel(
            str(msg.content),
            title=f"step {self.step} · tool_result",
            border_style=self.TOOL_RESULT_BORDER,
        )]

    @staticmethod
    def _format_args(args: dict) -> str:
        return json.dumps(args, ensure_ascii=False, indent=2)


def default_renderer_factory(console: Console) -> RendererFactory:
    """返回一个零参工厂，每次调都产出新 PanelRenderer 实例（step 自然归零）。"""
    return lambda: PanelRenderer(console)
