"""渲染层：消费 LangGraph astream_events v2 的事件，按 step 分组打印 Rich Panel。

task_write 工具结果走 rich.live.Live 原地刷新（同 turn 多次调用复用同一面板）；
finalize 时 stop Live，留下最终态在屏幕上（transient=False，与之前的 ANSI
折叠"消失"行为不同）。

answer panel 用 rich.markdown.Markdown 渲染，自动出代码块语法高亮。
"""

from __future__ import annotations

import json
from typing import AsyncIterator, Callable, Protocol

from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console, ConsoleRenderable
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel

_TASK_WRITE_TOOL_NAME = "task_write"
_SEPARATOR = "─" * 60


class Renderer(Protocol):
    async def render(self, events: AsyncIterator[dict]) -> None:
        """消费 astream_events v2 的事件流，按需打印到 console。"""
        ...

    async def finalize(self) -> None:
        """一轮（oneshot 单次 / REPL 一轮）结束时调，做视觉收束。"""
        ...


RendererFactory = Callable[[], Renderer]


class PanelRenderer:
    """把 ReAct 一轮的事件拆成 thinking / tool_call / tool_result / answer 四种 Panel。

    task_write 工具的 ToolMessage 走青色 `📋 任务清单` 特殊面板，并通过
    `rich.live.Live` 在同一 turn 内原地刷新（多次 task_write 复用同一面板，
    不会刷屏）。`finalize()` 时 stop Live 并打分隔线，最终态保留在屏幕上。

    step 计数器累在实例上，跨 turn 单调递增；REPL 切 thread_id 时由 REPL
    通过 renderer_factory() 换实例自然归零。
    """

    THINKING_BORDER = "dim"
    TOOL_CALL_BORDER = "blue"
    TOOL_RESULT_BORDER = "yellow"
    ANSWER_BORDER = "green"
    TASK_WRITE_BORDER = "cyan"

    def __init__(self, console: Console, debug: bool = False) -> None:
        self.console = console
        self.debug = debug
        self.step = 0
        # 本轮持有的 task_write Live 句柄；finalize 后清成 None
        self._task_live: Live | None = None

    async def render(self, events: AsyncIterator[dict]) -> None:
        async for event in events:
            for renderable in self._dispatch(event):
                self._emit(event, renderable)

    async def finalize(self) -> None:
        """一轮结束的视觉收束：stop Live（保留最终态在屏幕上），打分隔线。"""
        if self._task_live is not None:
            self._task_live.stop()
            self._task_live = None
        self.console.print(_SEPARATOR, style="dim")

    def _emit(self, event: dict, renderable: ConsoleRenderable) -> None:
        """task_write panel → Live update / start；其他 → console.print。"""
        if self._is_task_write_panel(event, renderable):
            if self._task_live is None:
                self._task_live = Live(
                    renderable,
                    console=self.console,
                    transient=False,
                    auto_refresh=False,
                )
                self._task_live.start()
            else:
                self._task_live.update(renderable, refresh=True)
            return
        self.console.print(renderable)

    @staticmethod
    def _is_task_write_panel(event: dict, renderable: ConsoleRenderable) -> bool:
        if event.get("event") != "on_tool_end":
            return False
        # LangGraph astream_events v2 把工具名放在顶层 event["name"]；
        # ToolMessage 自己也带 .name。两个来源任一命中即认。
        if event.get("name") == _TASK_WRITE_TOOL_NAME:
            return True
        output = event.get("data", {}).get("output")
        return getattr(output, "name", None) == _TASK_WRITE_TOOL_NAME

    def _dispatch(self, event: dict) -> list[ConsoleRenderable]:
        kind = event.get("event")
        if kind == "on_chat_model_end":
            self.step += 1
            return self._render_ai(event["data"]["output"])
        if kind == "on_tool_end":
            output = event["data"]["output"]
            # 同 _is_task_write_panel：顶层 event["name"] 是 LangGraph 的真实形状，
            # ToolMessage.name 是兜底（测试 fixture 也设了）
            tool_name = event.get("name") or getattr(output, "name", "") or ""
            return self._render_tool(output, tool_name)
        if kind == "on_chain_end" and self.debug:
            return self._render_reflection_if_any(event)
        return []

    def _render_reflection_if_any(self, event: dict) -> list[ConsoleRenderable]:
        """LangGraph 节点结束事件里，只有 name=='reflect' 的节点输出我们关心。"""
        if event.get("name") != "reflect":
            return []
        output = event.get("data", {}).get("output") or {}
        events: list[dict] = output.get("reflection_events", []) or []
        return [self._render_reflection_panel(ev) for ev in events]

    def _render_reflection_panel(self, ev: dict) -> Panel:
        body_lines = [
            f"[dim]judgment[/dim]:  {ev['judgment']}",
            f"[dim]reason[/dim]:    {ev['reasoning']}",
            f"[dim]action[/dim]:    {ev['suggested_action']}",
            f"[dim]trigger[/dim]:   {ev['triggered_by']}",
        ]
        if ev.get("hint_message"):
            body_lines.append(f"[dim]hint[/dim]:      {ev['hint_message']}")
        return Panel(
            "\n".join(body_lines),
            title=f"step {self.step} · reflection",
            border_style="dim",
        )

    def _render_ai(self, msg: AIMessage) -> list[ConsoleRenderable]:
        panels: list[ConsoleRenderable] = []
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
            # answer 走 Markdown 渲染：代码块自动语法高亮、列表/标题正常排版
            panels.append(Panel(
                Markdown(str(msg.content)),
                title=f"step {self.step} · answer",
                border_style=self.ANSWER_BORDER,
            ))
        return panels

    def _render_tool(self, msg: ToolMessage, tool_name: str = "") -> list[ConsoleRenderable]:
        if tool_name == _TASK_WRITE_TOOL_NAME:
            return [Panel(
                str(msg.content),
                title=f"step {self.step} · 📋 任务清单",
                border_style=self.TASK_WRITE_BORDER,
            )]
        return [Panel(
            str(msg.content),
            title=f"step {self.step} · tool_result",
            border_style=self.TOOL_RESULT_BORDER,
        )]

    @staticmethod
    def _format_args(args: dict) -> str:
        return json.dumps(args, ensure_ascii=False, indent=2)


def default_renderer_factory(console: Console, debug: bool = False) -> RendererFactory:
    """返回一个零参工厂，每次调都产出新 PanelRenderer 实例（step 自然归零）。"""
    return lambda: PanelRenderer(console, debug=debug)
