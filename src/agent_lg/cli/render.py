"""渲染层：消费 LangGraph astream_events v2 的事件，按 step 分组打印 Rich Panel。

Renderer 是 Protocol（结构化子类），不是 ABC——具体实现只需匹配签名即可。
PanelRenderer 是默认实现：on_chat_model_end + on_tool_end 两类事件。

任务收尾：调用方（oneshot / repl）每完成一轮调一次 renderer.finalize()。
TTY 下用 ANSI cursor up + erase line 折叠本轮 task_write 面板并打分隔线；
非 TTY 仅打分隔线。
"""

from __future__ import annotations

import json
from typing import AsyncIterator, Callable, Protocol

from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console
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

    task_write 工具的 ToolMessage 走青色 `📋 任务清单` 特殊面板（不走通用
    yellow tool_result 面板）。每渲染一次 task_write 面板，记录其行高，便于
    finalize() 时折叠。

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
        # 本轮（finalize 之前）渲染过的每个 task_write 面板的行高，用于 ANSI 折叠
        self._task_write_panel_lines: list[int] = []

    async def render(self, events: AsyncIterator[dict]) -> None:
        async for event in events:
            for panel in self._dispatch(event):
                self._print_and_track(event, panel)

    async def finalize(self) -> None:
        """一轮结束的视觉收束。

        TTY：把本轮 task_write 面板从屏幕上清掉，打分隔线。
        非 TTY：仅打分隔线（ANSI 清除不工作）。
        总是清空内部记录，准备下一轮。
        """
        if self.console.is_terminal and self._task_write_panel_lines:
            total_lines = sum(self._task_write_panel_lines)
            # CSI nA: 光标上移 n 行；CSI 0J: 从光标到屏幕末尾擦除
            self.console.file.write(f"\x1b[{total_lines}A\x1b[0J")
            self.console.file.flush()
        self.console.print(_SEPARATOR, style="dim")
        self._task_write_panel_lines = []

    def _print_and_track(self, event: dict, panel: Panel) -> None:
        """打印面板；如果是 task_write 面板，记录实际行高用于稍后折叠。"""
        if self._is_task_write_panel(event, panel):
            with self.console.capture() as cap:
                self.console.print(panel)
            text = cap.get()
            self.console.file.write(text)
            self.console.file.flush()
            line_count = text.count("\n")
            self._task_write_panel_lines.append(line_count)
        else:
            self.console.print(panel)

    @staticmethod
    def _is_task_write_panel(event: dict, panel: Panel) -> bool:
        if event.get("event") != "on_tool_end":
            return False
        # LangGraph astream_events v2 把工具名放在顶层 event["name"]；
        # ToolMessage 自己也带 .name。两个来源任一命中即认。
        if event.get("name") == _TASK_WRITE_TOOL_NAME:
            return True
        output = event.get("data", {}).get("output")
        return getattr(output, "name", None) == _TASK_WRITE_TOOL_NAME

    def _dispatch(self, event: dict) -> list[Panel]:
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

    def _render_reflection_if_any(self, event: dict) -> list[Panel]:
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

    def _render_tool(self, msg: ToolMessage, tool_name: str = "") -> list[Panel]:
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
