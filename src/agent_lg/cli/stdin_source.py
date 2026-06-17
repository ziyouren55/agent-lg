"""StdinInputSource: prompt_toolkit + SIGINT guard 的 CLI 实现。

把原来 repl.py 里的 PromptSession 与 sigint guard 全搬过来；repl.py 通过
InputSource Protocol 解耦，不再直接关心 prompt_toolkit/SIGINT。

SIGINT 行为：
- 任务期：handler set cancel_event，REPL 主循环 await 后调 _request_cancel
- 空闲期：默认 KI，让 prompt_async 抛出，REPL 走双击退出窗口
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from collections.abc import Callable
from typing import Any

from prompt_toolkit import PromptSession


class StdinInputSource:
    """实现 InputSource Protocol。

    构造装 sigint guard、起 PromptSession；close 还原 sigint + 关 pipe。
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        has_current_turn: Callable[[], bool],
        *,
        bottom_toolbar: Callable[[], Any] | None = None,
    ) -> None:
        # bottom_toolbar 是 prompt_toolkit 的同步 callable, 每次 redraw 调一次,
        # 返回 str / FormattedText / list[(style, text)]; None 时 pt 不渲染底栏.
        # 取值要 SYNC: 不能 await — 调用方需在 turn 结束时把数据塞进闭包能读的位置.
        self._session: PromptSession[str] = PromptSession(bottom_toolbar=bottom_toolbar)
        self._cancel_event = asyncio.Event()
        self._reinstall, self._cleanup = _install_sigint_guard(
            loop=loop,
            cancel_event=self._cancel_event,
            has_current_turn=has_current_turn,
        )

    async def read_line(self) -> str:
        # prompt_toolkit 在 SIGINT 抛 KI、EOF 抛 EOFError，与 input() 一致。
        # 内部 Application 用 asyncio task，被 SIGINT 取消时可能逃逸成
        # CancelledError——统一翻译成 KI，让上层走同一条 except 路径。
        try:
            line = await self._session.prompt_async("> ")
        except asyncio.CancelledError as e:
            raise KeyboardInterrupt from e
        # prompt_toolkit pop 自己的 SIGINT handler 时不还原 wakeup_fd 链，
        # 必须每次 prompt 退出后重装一遍。
        self._reinstall()
        return line

    @property
    def cancel_event(self) -> asyncio.Event:
        return self._cancel_event

    async def close(self) -> None:
        self._cleanup()


SigintGuard = tuple[Callable[[], None], Callable[[], None]]
"""SIGINT 哨兵句柄：(reinstall, cleanup)。reinstall 每次 prompt 退出后调；
cleanup 在 close() 调。"""


def _install_sigint_guard(
    loop: asyncio.AbstractEventLoop | None,
    cancel_event: asyncio.Event,
    has_current_turn: Callable[[], bool],
) -> SigintGuard:
    """装 SIGINT 哨兵。Windows stub / Unix 真实现分派。"""
    if sys.platform == "win32":
        return _install_sigint_guard_windows_stub()
    assert loop is not None, "unix path requires a running loop"
    return _install_sigint_guard_unix(loop, cancel_event, has_current_turn)


def _install_sigint_guard_unix(
    loop: asyncio.AbstractEventLoop,
    cancel_event: asyncio.Event,
    has_current_turn: Callable[[], bool],
) -> SigintGuard:
    """Unix 实现：signal.signal + set_wakeup_fd + loop.add_reader 三件套。

    任务期：handler call_soon_threadsafe(cancel_event.set)。
    空闲期：default_int_handler 抛 KI，prompt_async 接住后走 REPL 双击窗口。
    """
    rfd, wfd = os.pipe()
    os.set_blocking(rfd, False)
    os.set_blocking(wfd, False)
    old_handler = signal.getsignal(signal.SIGINT)
    old_wakeup_fd = signal.set_wakeup_fd(wfd)

    def handler(signum: int, frame: Any) -> None:
        if has_current_turn():
            loop.call_soon_threadsafe(cancel_event.set)
            return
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
    """Windows stub：打 RuntimeWarning 不装。"""
    import warnings

    warnings.warn(
        "agent-lg REPL 的 SIGINT 守护当前仅在 Unix（macOS / Linux）下完整可用。"
        "已知限制：任务期反复 Ctrl+C 可能触发 asyncio 内部累加并出 traceback。"
        "建议使用 WSL 或单次模式。",
        RuntimeWarning,
        stacklevel=3,
    )
    return (lambda: None), (lambda: None)
