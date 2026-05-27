# src/agent_lg/cli/repl.py
"""REPL 模式：跨轮记忆走 LangGraph InMemorySaver + thread_id (UUID)。

本文件的 Ctrl+C 处理只占位（_run_turn 还没 catch KeyboardInterrupt），
完整取消语义在 Task 8 / 9 补齐。
"""

from __future__ import annotations

import argparse
import asyncio
import time
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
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
            except KeyboardInterrupt:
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
        except KeyboardInterrupt:
            await self._cancel_current_turn()
            raise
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
            raise SystemExit(0)
        self._last_interrupt_at = now
        self.console.print("[yellow]任务已取消。再按一次 Ctrl+C 退出。[/yellow]")

    # Task 9 接手：合成 ToolMessage 修圆 graph 状态
    async def _cancel_current_turn(self) -> None:
        pass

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
