"""AgentTuiApp：Textual 全屏应用 + run_tui 入口。

Textual 事件驱动取代 Repl.run() 主循环：Input.Submitted 起 turn worker，
worker 调 run_turn 喂 TuiEventSink。键盘：Ctrl+C 退出 / ESC 中止 / 回车发送。
"""

from __future__ import annotations

import asyncio
import argparse
import logging

from dotenv import load_dotenv
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Footer, Input, Static
from textual.worker import Worker

from agent_lg.errors import AgentError
from agent_lg.runtime import CancellationToken, run_turn
from agent_lg.tui.event_sink import TuiEventSink
from agent_lg.tui.runtime import TuiRuntime, build_tui_runtime
from agent_lg.tui.widgets import UserMessage

_logger = logging.getLogger(__name__)


class AgentTuiApp(App):
    """agent-lg tui 全屏应用。"""

    BINDINGS = [
        Binding("ctrl+c", "quit", "退出", priority=True),
        Binding("escape", "abort_turn", "中止"),
    ]

    def __init__(self, runtime: TuiRuntime) -> None:
        super().__init__()
        self._runtime = runtime
        self._sink: TuiEventSink | None = None
        self._turn_worker: Worker | None = None
        self._token: CancellationToken | None = None

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="log")
        yield Input(id="prompt", placeholder="输入消息，回车发送")
        yield Footer()

    def on_mount(self) -> None:
        log = self.query_one("#log", VerticalScroll)
        self._sink = TuiEventSink(log)
        self.query_one("#prompt", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        # 防重入：turn 忙时忽略新提交。
        if self._turn_worker is not None and self._turn_worker.is_running:
            return
        text = event.value.strip()
        if not text:
            return
        event.input.value = ""
        log = self.query_one("#log", VerticalScroll)
        log.mount(UserMessage(text))
        log.anchor()
        # @work 方法调用时同步返回 Worker，直接接住供 action_abort_turn 取消。
        self._turn_worker = self._run_turn(text)

    @work(exclusive=True, exit_on_error=False)
    async def _run_turn(self, text: str) -> None:
        assert self._sink is not None
        self._token = CancellationToken()
        try:
            async for ev in run_turn(
                self._runtime.app,
                text,
                thread_id=self._runtime.thread_id,
                token=self._token,
            ):
                await self._sink.handle(ev)
        except AgentError as exc:
            await self._mount_error(f"错误：{type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001 — 前端兜底，不崩 App
            _logger.exception("tui turn worker 异常")
            await self._mount_error(f"意外错误：{type(exc).__name__}: {exc}")
        finally:
            # 前端拥有流清理: 无论正常结束/异常/被 cancel(worker.cancel 硬中断),
            # 都停掉可能残留的 MarkdownStream(避免后台任务泄漏)。事件驱动的
            # _stop_stream 在 GeneratorExit/worker-cancel 路径拿不到
            # on_chat_model_end/on_cancelled, 所以清理不能只靠事件。
            # shield 保证 close_stream 即使在 CancelledError 传播中也能跑完。
            if self._sink is not None:
                try:
                    await asyncio.shield(self._sink.close_stream())
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
            self._token = None

    async def _mount_error(self, msg: str) -> None:
        log = self.query_one("#log", VerticalScroll)
        await log.mount(Static(f"[red]{msg}[/red]"))
        log.anchor()

    def action_abort_turn(self) -> None:
        """ESC：中止当前 turn（不退出 App）。"""
        if self._token is not None:
            self._token.cancel()
        if self._turn_worker is not None and self._turn_worker.is_running:
            self._turn_worker.cancel()


async def run_tui(args: argparse.Namespace) -> None:
    """tui 入口协程：装配 runtime + 起 Textual App。"""
    load_dotenv()
    from agent_lg.config.settings import get_settings
    from agent_lg.permissions.context import set_permission_context

    settings = get_settings()
    # MVP 无审批 UI：非交互权限上下文，避免审批挂起无人应答（spec §7）。
    set_permission_context(interactive=False)
    runtime = await build_tui_runtime(settings)
    app = AgentTuiApp(runtime)
    await app.run_async()
