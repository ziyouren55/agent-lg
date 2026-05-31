# src/agent_lg/cli/repl.py
"""REPL 模式：跨轮记忆走 LangGraph InMemorySaver + thread_id (UUID)。

输入与取消信号都从 InputSource Protocol 拿，REPL 主循环不再直接关心
prompt_toolkit / SIGINT —— 这些细节都封在 StdinInputSource 里。

Ctrl+C 处理（StdinInputSource 实现里）：
- 任务执行期：sigint handler set source.cancel_event，REPL 主循环 await
  到后调 _request_cancel 集中点（同时 cancel token + task）
- 空闲提示符：sigint handler 走默认 KI，prompt_async 抛出后走 1 秒双击
  窗口；单击只提示，防误触
- Ctrl+D：显式 EOFError，直接 bye
"""

from __future__ import annotations

import argparse
import asyncio
import time
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from rich.console import Console
from rich.panel import Panel

from agent_lg.cli.input_source import InputSource
from agent_lg.cli.render import Renderer, RendererFactory, default_renderer_factory
from agent_lg.cli.slash import dispatch
from agent_lg.cli.stdin_source import StdinInputSource
from agent_lg.errors import AgentError
from agent_lg.graphs import build_react_graph
from agent_lg.llm import create_chat_model
from agent_lg.runtime import CancellationToken, run_turn
from agent_lg.tools import BUILTIN_TOOLS

DOUBLE_INTERRUPT_WINDOW_SEC = 1.0


class Repl:
    def __init__(
        self,
        app: CompiledStateGraph,
        console: Console,
        renderer_factory: RendererFactory,
        source: InputSource,
    ) -> None:
        self.app = app
        self.console = console
        self.renderer_factory = renderer_factory
        self.renderer: Renderer = renderer_factory()
        self.source = source
        self.thread_id = uuid4().hex
        self._last_interrupt_at = 0.0
        # 当前 turn 的 task。前端（StdinInputSource）的 sigint handler 通过
        # has_current_turn closure 间接读这个引用。
        self._current_turn_task: asyncio.Task[Any] | None = None
        self._current_token: CancellationToken | None = None

    @property
    def config(self) -> dict[str, Any]:
        return {"configurable": {"thread_id": self.thread_id}}

    async def run(self) -> None:
        self._print_banner()
        try:
            while True:
                try:
                    line = await self.source.read_line()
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

                # 每轮开 token + 清 cancel_event（REPL 负责 clear，前端只 set）
                self._current_token = CancellationToken()
                self.source.cancel_event.clear()
                self._current_turn_task = asyncio.create_task(
                    self._run_turn(line, self._current_token),
                    name="repl-turn",
                )
                cancel_waiter = asyncio.create_task(
                    self.source.cancel_event.wait(),
                    name="cancel-waiter",
                )
                done, _ = await asyncio.wait(
                    [self._current_turn_task, cancel_waiter],
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if cancel_waiter in done and not self._current_turn_task.done():
                    # 取消事件先到：调集中点同时 cancel token + task
                    self._request_cancel()
                else:
                    # turn 先到，cancel_waiter 不再需要
                    cancel_waiter.cancel()

                # 等 turn 真正结束（无论是 cancel 后清理还是正常完成）
                try:
                    await self._current_turn_task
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
                finally:
                    self._current_turn_task = None
                    self._current_token = None
        finally:
            await self.source.close()

    async def _run_turn(self, prompt: str, token: CancellationToken) -> None:
        try:
            await self.renderer.render(
                run_turn(self.app, prompt, thread_id=self.thread_id, token=token)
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
        finally:
            # 无论 render 正常返回 / 抛 AgentError / 抛其他异常 / 被
            # CancelledError 击穿，都要让 renderer 跑视觉收尾（折叠
            # task_write 面板 + 打分隔线），保证用户看到干净的回合边界。
            await self.renderer.finalize()

    def _handle_idle_interrupt(self) -> None:
        """空闲提示符按 Ctrl+C：双击窗口内退出，否则只提示。

        防误触：单次 Ctrl+C 不应让用户丢掉 REPL 会话和跨轮记忆。
        """
        now = time.monotonic()
        if (
            self._last_interrupt_at != 0.0
            and (now - self._last_interrupt_at) < DOUBLE_INTERRUPT_WINDOW_SEC
        ):
            self.console.print("[bold red]bye[/bold red]")
            self._last_interrupt_at = 0.0
            raise SystemExit(0)
        self._last_interrupt_at = now
        self.console.print(
            "[yellow]再按一次 Ctrl+C 退出（或输入 /exit）。[/yellow]"
        )

    def _request_cancel(self) -> None:
        """取消请求集中点：先 set token flag、再 cancel task。

        token.cancel() 让协作式工具立刻看见取消标记，task.cancel() 在 await
        边界硬中断。token.cancel() 是同步的、不阻塞。

        前端取消信号（StdinInputSource sigint handler / Web 取消按钮）经
        cancel_event 派回 REPL 主循环，主循环再调这一个入口。

        Phase 2B 起 subagent 后这里加"级联 cancel 所有 child token"。
        """
        if self._current_token is not None:
            self._current_token.cancel()
        if self._current_turn_task is not None and not self._current_turn_task.done():
            self._current_turn_task.cancel()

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
    # 给 checkpointer 的 serde 注册 PruneStats，避免 LangGraph 1.2 起的
    # "Deserializing unregistered type" 噪音警告（每轮 checkpoint 刷一次）。
    # 必须传 allowed_msgpack_modules=tuple(...) 而不是默认 permissive(True)；
    # permissive 模式下 with_msgpack_allowlist() 是 no-op，仍会警告。
    # tuple 里要列出我们用到的所有自定义类型 + 默认 SAFE 之外的常用类型。
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    from agent_lg.context.prune import PruneStats

    serde = JsonPlusSerializer(allowed_msgpack_modules=(PruneStats,))
    app = build_react_graph(
        llm=create_chat_model(),
        tools=BUILTIN_TOOLS,
        checkpointer=InMemorySaver(serde=serde),
    )
    loop = asyncio.get_running_loop()

    # forward reference：StdinInputSource 构造时要 has_current_turn callable，
    # 但 has_current_turn 要读 repl._current_turn_task。用 closure + dict
    # 占位解决 —— SIGINT 真正触发时 repl 已赋值。
    repl_holder: dict[str, "Repl | None"] = {"repl": None}

    def has_current_turn() -> bool:
        repl = repl_holder["repl"]
        return (
            repl is not None
            and repl._current_turn_task is not None
            and not repl._current_turn_task.done()
        )

    source = StdinInputSource(loop=loop, has_current_turn=has_current_turn)
    repl = Repl(
        app=app,
        console=console,
        renderer_factory=default_renderer_factory(console, debug=args.debug),
        source=source,
    )
    repl_holder["repl"] = repl
    await repl.run()
