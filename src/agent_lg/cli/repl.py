# src/agent_lg/cli/repl.py
"""REPL 模式：跨轮记忆走 LangGraph InMemorySaver + thread_id (UUID)。

Ctrl+C 处理：
- 任务执行期：单击取消任务回到提示符（合成 [CANCELLED] ToolMessage 修圆
  graph 状态），不进入双击退出窗口——用户在跑任务时按 Ctrl+C 是明确的
  "取消任务"意图，不该把它算作"想退出 CLI 的第一击"
- 空闲提示符：1 秒内连按两次才退出 CLI；单击只提示。这样防误触，避免
  单次手抖丢掉 REPL 会话与跨轮记忆
- Ctrl+D：直接 bye（显式 EOF，无误触风险）

行编辑与输入：用 `prompt_toolkit.PromptSession.prompt_async` 替代
`asyncio.to_thread(input, ...)`。prompt_toolkit 直接在事件循环里读
stdin，**不起工作线程**——彻底消除"input 工作线程卡 read(2) 导致 SIGINT
后 asyncio.run 无法 join、第二次 Ctrl+C 砸 threading 模块"的问题。
顺带免费拿到：中文按字符删、左右光标、↑↓ 内存历史。"""

from __future__ import annotations

import argparse
import asyncio
import time
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from prompt_toolkit import PromptSession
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
        # 一个 REPL 实例一个 session，自动维护内存历史（用户在本次会话里
        # 按↑能调出之前的 prompt）。/clear 不重置 session：它只换 thread_id
        # 与 renderer，不动输入历史——用户要复用之前的 prompt 字面量。
        self._session: PromptSession[str] = PromptSession()

    @property
    def config(self) -> dict[str, Any]:
        return {"configurable": {"thread_id": self.thread_id}}

    async def run(self) -> None:
        self._print_banner()
        while True:
            try:
                line = await self._read_line()
            except EOFError:
                # Ctrl+D：显式 EOF，直接 bye（无误触风险）
                self.console.print("\nbye")
                return
            except KeyboardInterrupt:
                # 空闲提示符按 Ctrl+C：避免误触，走双击窗口才真退出，
                # 第一次只提示
                self._handle_idle_interrupt()
                continue
            if not line.strip():
                continue
            if line.startswith("/"):
                should_exit = dispatch(line, self)
                if should_exit:
                    return
                continue
            try:
                await self._run_turn(line)
                # 一轮正常跑完，清空空闲提示符的双击窗口（用户明显在用）
                self._last_interrupt_at = 0.0
            except (KeyboardInterrupt, asyncio.CancelledError):
                # 任务执行期 Ctrl+C：单击就够，取消任务回到提示符。
                # SIGINT 在 asyncio.run 下到协程是 CancelledError，不是 KI；
                # 两种都接才覆盖真实路径。
                try:
                    self._cancel_current_turn()
                except Exception as e:
                    self.console.print(
                        f"[yellow]（清理状态时出错：{type(e).__name__}: {e}）[/yellow]"
                    )
                self.console.print("[yellow]任务已取消。[/yellow]")
                # 不进双击窗口：用户在跑任务时按 Ctrl+C 是明确的"取消任务"
                # 意图，不该把它算作"想退出 CLI 的第一击"
                self._last_interrupt_at = 0.0

    async def _read_line(self) -> str:
        # prompt_toolkit 在 SIGINT 抛 KeyboardInterrupt、EOF 抛 EOFError，
        # 与 input() 一致；上层 run() 的 except 不需要改。
        # 但 prompt_toolkit 内部的 Application 用 asyncio task，被 SIGINT
        # 取消时可能逃逸成 CancelledError——统一翻译成 KI，让 run() 走同一条路。
        try:
            return await self._session.prompt_async("> ")
        except asyncio.CancelledError as e:
            raise KeyboardInterrupt from e

    async def _run_turn(self, prompt: str) -> None:
        try:
            inputs = {"messages": [HumanMessage(content=prompt)]}
            await self.renderer.render(
                self.app.astream_events(inputs, config=self.config, version="v2")
            )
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

    def _handle_idle_interrupt(self) -> None:
        """空闲提示符按 Ctrl+C：双击窗口内退出，否则只提示。

        防误触：单次 Ctrl+C 不应让用户丢掉 REPL 会话和跨轮记忆。
        """
        now = time.monotonic()
        if self._last_interrupt_at != 0.0 and (now - self._last_interrupt_at) < DOUBLE_INTERRUPT_WINDOW_SEC:
            self.console.print("[bold red]bye[/bold red]")
            self._last_interrupt_at = 0.0
            raise SystemExit(0)
        self._last_interrupt_at = now
        self.console.print(
            "[yellow]再按一次 Ctrl+C 退出（或输入 /exit）。[/yellow]"
        )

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
            "(输入 /help 看命令；任务执行中 Ctrl+C 取消，空闲时连按两次 Ctrl+C 退出)"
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
