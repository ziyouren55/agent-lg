# src/agent_lg/cli/repl.py
"""REPL 模式：跨轮记忆走 LangGraph InMemorySaver + thread_id (UUID)。

Ctrl+C 处理：单击取消当前轮（合成 [CANCELLED] ToolMessage 修圆 graph
状态），1 秒内再按一次退出 REPL；空闲提示符按 Ctrl+C 直接退出。

行编辑：模块顶部 `import readline` 让 `input()` 走 readline / libedit，
中文按字符删、方向键、↑↓ 历史都正常工作（不 import 时退格按字节走，
中文字会"半删"残留空格）。"""

from __future__ import annotations

import argparse
import asyncio
import readline  # noqa: F401  启用 input() 的行编辑（按字符删、方向键、历史）
import time
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from rich.console import Console
from rich.panel import Panel

from agent_lg.cli.render import Renderer, RendererFactory, default_renderer_factory
from agent_lg.cli.slash import dispatch
from agent_lg.errors import AgentError
from agent_lg.graphs import build_react_graph
from agent_lg.llm import create_chat_model
from agent_lg.tools import BUILTIN_TOOLS

DOUBLE_INTERRUPT_WINDOW_SEC = 1.0


class Repl:
    def __init__(
        self,
        app: CompiledStateGraph,
        console: Console,
        renderer_factory: RendererFactory,
    ) -> None:
        self.app = app
        self.console = console
        self.renderer_factory = renderer_factory
        self.renderer: Renderer = renderer_factory()
        self.thread_id = uuid4().hex
        self._last_interrupt_at = 0.0

    @property
    def config(self) -> dict[str, Any]:
        return {"configurable": {"thread_id": self.thread_id}}

    async def run(self) -> None:
        self._print_banner()
        while True:
            try:
                line = await self._read_line()
            except (EOFError, KeyboardInterrupt):
                self.console.print("\nbye")
                return
            if not line.strip():
                continue
            if line.startswith("/"):
                should_exit = dispatch(line, self)
                if should_exit:
                    return
                continue
            try:
                await self._run_turn(line)
            except (KeyboardInterrupt, asyncio.CancelledError):
                # SIGINT 在 asyncio.run 下到协程是 CancelledError，不是 KI。
                # 旧版只接 KI，导致 Ctrl+C 时 cancel 直冲 asyncio.run，把 traceback
                # 打印到终端。两种都接才覆盖真实路径。
                try:
                    self._cancel_current_turn()
                except Exception as e:
                    self.console.print(
                        f"[yellow]（清理状态时出错：{type(e).__name__}: {e}）[/yellow]"
                    )
                self._handle_interrupt()

    async def _read_line(self) -> str:
        return await asyncio.to_thread(input, "> ")

    async def _run_turn(self, prompt: str) -> None:
        try:
            inputs = {"messages": [HumanMessage(content=prompt)]}
            await self.renderer.render(
                self.app.astream_events(inputs, config=self.config, version="v2")
            )
            self._last_interrupt_at = 0.0
        except AgentError as exc:
            self.console.print(Panel(
                f"{type(exc).__name__}: {exc}",
                title="错误",
                border_style="red",
            ))
        except Exception as exc:
            self.console.print(Panel(
                f"{type(exc).__name__}: {exc}",
                title="意外错误",
                border_style="red",
            ))

    def _handle_interrupt(self) -> None:
        now = time.monotonic()
        if self._last_interrupt_at != 0.0 and (now - self._last_interrupt_at) < DOUBLE_INTERRUPT_WINDOW_SEC:
            self.console.print("[bold red]bye[/bold red]")
            self._last_interrupt_at = 0.0  # 干净退出，避免被外层 catch 时残留
            raise SystemExit(0)
        self._last_interrupt_at = now
        self.console.print("[yellow]任务已取消。再按一次 Ctrl+C 退出。[/yellow]")

    # Task 9 接手：合成 ToolMessage 修圆 graph 状态
    def _cancel_current_turn(self) -> None:
        """Ctrl+C 后修圆 graph 状态。

        如果最后一条 AIMessage 含未配对的 tool_calls，给每个补一条
        [CANCELLED] ToolMessage，避免下一轮 OpenAI 协议报错。
        """
        config = {"configurable": {"thread_id": self.thread_id}}
        snap = self.app.get_state(config)
        messages = snap.values.get("messages", [])
        if not messages:
            return

        last_ai: AIMessage | None = None
        last_ai_idx = -1
        for i in range(len(messages) - 1, -1, -1):
            m = messages[i]
            if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                last_ai = m
                last_ai_idx = i
                break
        if last_ai is None:
            return

        paired_ids: set[str] = set()
        for m in messages[last_ai_idx + 1:]:
            if isinstance(m, ToolMessage):
                paired_ids.add(m.tool_call_id)

        unpaired = [tc for tc in last_ai.tool_calls if tc["id"] not in paired_ids]
        if not unpaired:
            return

        synthetic = [
            ToolMessage(
                content="[CANCELLED] User pressed Ctrl+C. This tool call was not executed.",
                tool_call_id=tc["id"],
            )
            for tc in unpaired
        ]
        self.app.update_state(config, {"messages": synthetic})

    def _print_banner(self) -> None:
        self.console.print(
            "[bold]agent-lg REPL[/bold]  "
            "(输入 /help 看命令；Ctrl+C 取消任务，连按两次退出)"
        )


async def run_repl(args: argparse.Namespace) -> None:
    load_dotenv()
    console = Console()
    app = build_react_graph(
        llm=create_chat_model(),
        tools=BUILTIN_TOOLS,
        checkpointer=InMemorySaver(),
    )
    repl = Repl(app, console, default_renderer_factory(console))
    await repl.run()
