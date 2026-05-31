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
import os
import signal
import sys
import time
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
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
from agent_lg.runtime import CancellationToken, run_turn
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
        # 当前 turn 的 task。SIGINT handler 通过 closure 拿到这个引用，
        # 任务期 Ctrl+C 时 cancel 它（仅它），不动 loop 上其他 task。
        self._current_turn_task: asyncio.Task[Any] | None = None
        self._current_token: CancellationToken | None = None

    @property
    def config(self) -> dict[str, Any]:
        return {"configurable": {"thread_id": self.thread_id}}

    async def run(self) -> None:
        self._print_banner()
        loop = asyncio.get_running_loop()
        reinstall, cleanup = _install_sigint_guard(
            loop,
            request_cancel=self._request_cancel,
            has_current_turn=lambda: (
                self._current_turn_task is not None
                and not self._current_turn_task.done()
            ),
        )
        try:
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
                    reinstall()
                    self._handle_idle_interrupt()
                    continue
                # prompt_async 正常返回也要重装：prompt_toolkit pop 时
                # 不还原 wakeup_fd 链
                reinstall()
                if not line.strip():
                    continue
                if line.startswith("/"):
                    should_exit = dispatch(line, self)
                    if should_exit:
                        return
                    continue
                try:
                    self._current_token = CancellationToken()
                    self._current_turn_task = asyncio.create_task(
                        self._run_turn(line, self._current_token),
                        name="repl-turn",
                    )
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
            cleanup()

    async def _read_line(self) -> str:
        # prompt_toolkit 在 SIGINT 抛 KeyboardInterrupt、EOF 抛 EOFError，
        # 与 input() 一致；上层 run() 的 except 不需要改。
        # 但 prompt_toolkit 内部的 Application 用 asyncio task，被 SIGINT
        # 取消时可能逃逸成 CancelledError——统一翻译成 KI，让 run() 走同一条路。
        try:
            return await self._session.prompt_async("> ")
        except asyncio.CancelledError as e:
            raise KeyboardInterrupt from e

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
        if self._last_interrupt_at != 0.0 and (now - self._last_interrupt_at) < DOUBLE_INTERRUPT_WINDOW_SEC:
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

        SIGINT handler（任务期）经 loop.call_soon_threadsafe 派回这里；未来
        Web/TUI 前端的取消按钮也调这一个入口。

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


SigintGuard = tuple[Callable[[], None], Callable[[], None]]
"""SIGINT 哨兵句柄：(reinstall, cleanup)。

- reinstall(): 每次 prompt_async 退出后调，重装 signal.signal + set_wakeup_fd。
  prompt_toolkit 在 prompt_async 期间会 push 自己的 SIGINT handler 并在退出时
  pop——但它 pop 时不会还原 wakeup_fd 链，必须我们自己在 prompt 退出后重装一遍。
- cleanup(): 退出 REPL 时调，restore 旧 handler/旧 wakeup_fd、关 pipe。
"""


def _install_sigint_guard(
    loop: asyncio.AbstractEventLoop | None,
    request_cancel: Callable[[], None],
    has_current_turn: Callable[[], bool],
) -> SigintGuard:
    """装 SIGINT 哨兵。Windows 走 stub（警告 + no-op），Unix 走真实现。"""
    if sys.platform == "win32":
        return _install_sigint_guard_windows_stub()
    assert loop is not None, "unix path requires a running loop"
    return _install_sigint_guard_unix(loop, request_cancel, has_current_turn)


def _install_sigint_guard_unix(
    loop: asyncio.AbstractEventLoop,
    request_cancel: Callable[[], None],
    has_current_turn: Callable[[], bool],
) -> SigintGuard:
    """Unix 实现：signal.signal + set_wakeup_fd + loop.add_reader 三件套。

    与 loop.add_signal_handler 不同，signal.signal 与 prompt_toolkit 在同一层
    API 共享资源——prompt_toolkit 进 prompt push 自己的 handler，退出时 restore
    我们装的；任务期我们的 handler 在岗，把 cancel 派给 request_cancel
    集中点，由它同时 cancel token 和 task。
    """
    rfd, wfd = os.pipe()
    os.set_blocking(rfd, False)
    os.set_blocking(wfd, False)

    old_handler = signal.getsignal(signal.SIGINT)
    old_wakeup_fd = signal.set_wakeup_fd(wfd)

    def handler(signum: int, frame: Any) -> None:
        if has_current_turn():
            loop.call_soon_threadsafe(request_cancel)
            return
        # 空闲态：回退到默认语义抛 KI，让 _read_line 的 except KeyboardInterrupt
        # 路径接管走双击窗口。不退则 SIGINT 在空闲态变 no-op，单击 Ctrl+C 退不了 REPL。
        signal.default_int_handler(signum, frame)

    def reinstall() -> None:
        signal.signal(signal.SIGINT, handler)
        signal.set_wakeup_fd(wfd)

    reinstall()

    def drain(fd: int) -> None:
        try:
            os.read(fd, 4096)
        except BlockingIOError:
            pass

    loop.add_reader(rfd, drain, rfd)

    def cleanup() -> None:
        try:
            loop.remove_reader(rfd)
        except Exception:
            pass
        try:
            signal.set_wakeup_fd(old_wakeup_fd)
        except (ValueError, OSError):
            pass
        try:
            signal.signal(signal.SIGINT, old_handler)
        except (TypeError, ValueError):
            pass
        for fd in (rfd, wfd):
            try:
                os.close(fd)
            except OSError:
                pass

    return reinstall, cleanup


def _install_sigint_guard_windows_stub() -> SigintGuard:
    """Windows stub：打 RuntimeWarning 不装。

    真支持需要 socket.socketpair() 替 pipe、SelectorEventLoop 替 ProactorEventLoop、
    并重新验证 prompt_toolkit Windows 后端的 SIGINT 接管行为。属独立课题。
    """
    import warnings

    warnings.warn(
        "agent-lg REPL 的 SIGINT 守护当前仅在 Unix（macOS / Linux）下完整可用。"
        "已知限制：任务期反复 Ctrl+C 可能触发 asyncio 内部累加并出 traceback。"
        "建议使用 WSL 或单次模式。",
        RuntimeWarning,
        stacklevel=3,
    )
    return (lambda: None), (lambda: None)


async def run_repl(args: argparse.Namespace) -> None:
    load_dotenv()
    console = Console()
    app = build_react_graph(
        llm=create_chat_model(),
        tools=BUILTIN_TOOLS,
        checkpointer=InMemorySaver(),
    )
    repl = Repl(app, console, default_renderer_factory(console, debug=args.debug))
    await repl.run()
