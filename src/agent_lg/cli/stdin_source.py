"""StdinInputSource: prompt_toolkit + SIGINT guard 的 CLI 实现。

方式 E(2026-07-08)后:
- pt raw mode 下 Ctrl+C 是 stdin 字节 \\x03,被 pt key binding 捕获 ——
  **不产生 SIGINT signal**。空闲期通过 override pt 默认的 @handle("c-c")
  binding 走 pt native cancellation:
    pt 默认: event.app.exit(exception=KeyboardInterrupt())  ← 抛 KI
    我们:    cancel_event.set() + event.app.exit()  ← 干净返回 None
  prompt_async 返回 None → read_line 翻译 KeyboardInterrupt。
- 任务期(pt 已退出,raw mode 关闭)Ctrl+C 走真 SIGINT signal,
  由 _install_sigint_guard_unix 装的 handler 处理,REPL 主循环消费 event。
- 两路都 set 同一个 cancel_event:逻辑单入口,物理分两路。

关联文档:
- 前身设计 `mydocs/specs/2026-05-28-sigint-guard-design.md` 三件套完全保留
  (`signal.signal` + `signal.set_wakeup_fd` + `loop.add_reader`)
- 方案三设计 `mydocs/specs/2026-07-07-sigint-guard-cancel-event-design.md`
- 根因笔记 `mydocs/problems/2026-07-08-pt-raw-mode-swallows-sigint.md`
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import types
from collections.abc import Callable

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, ThreadedCompleter
from prompt_toolkit.key_binding import KeyBindings


class StdinInputSource:
    """实现 InputSource Protocol。

    构造装 sigint guard、起 PromptSession;close 还原 sigint + 关 pipe。
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        bottom_toolbar: Callable[[], object] | None = None,
        completer: Completer | None = None,
    ) -> None:
        # bottom_toolbar 是 prompt_toolkit 的同步 callable, 每次 redraw 调一次,
        # 返回 str / FormattedText / list[(style, text)]; None 时 pt 不渲染底栏.
        # 取值要 SYNC: 不能 await —— 调用方需在 turn 结束时把数据塞进闭包能读的位置.
        self._cancel_event = asyncio.Event()

        # 方式 E(2026-07-08 手测修正)后:
        # pt 的 raw mode 下 Ctrl+C 是 stdin 字节 \x03,被 pt key binding 捕获 ——
        # **不产生 SIGINT signal**。我们装的 signal.signal handler 只在任务期
        # (pt 已退出、raw mode 关闭)才被调。空闲期 Ctrl+C 通过 override pt
        # 默认的 @handle("c-c") binding 走 pt native cancellation:
        #   pt 默认: event.app.exit(exception=KeyboardInterrupt())  ← 抛 KI
        #   我们:    cancel_event.set() + event.app.exit()  ← 干净返回 None
        kb = KeyBindings()

        @kb.add("c-c")
        def _handle_ctrl_c(event: object) -> None:
            # 空闲期 Ctrl+C:set cancel_event + 让 pt 干净退出(无 exception)。
            # read_line 观察到 prompt_async 返回 None 后翻译 KeyboardInterrupt。
            #
            # 防重入:双击 Ctrl+C 时,pt 第一次 app.exit() 后 shutdown 是异步的
            # (多个 tick),第二次 Ctrl+C 会再次触发本 binding。若对已在 exit
            # 中的 app 再调 app.exit(),会做一次 cancel scope pop —— 但那个
            # scope 已被第一次 exit pop 过 → anyio "Attempted to exit a cancel
            # scope that isn't the current tasks's current cancel scope"。
            # 用 cancel_event.is_set() 做幂等哨:第一次未 set,走完整路径;
            # 第二次已 set,只 set(no-op)不再调 app.exit()。
            if self._cancel_event.is_set():
                return
            self._cancel_event.set()
            event.app.exit()  # type: ignore[attr-defined]

        self._session: PromptSession[str] = PromptSession(
            bottom_toolbar=bottom_toolbar,
            key_bindings=kb,
            completer=ThreadedCompleter(completer) if completer is not None else None,
            complete_while_typing=completer is not None,
        )
        self._reinstall, self._cleanup = _install_sigint_guard(
            loop=loop,
            cancel_event=self._cancel_event,
            get_pt_app_exit=self._try_exit_pt_app,
        )

    async def read_line(self) -> str:
        """读一行用户输入。

        方式 E(2026-07-08)后:空闲期 Ctrl+C 由 pt 自定义 key binding 处理 ——
        binding 内 set cancel_event + app.exit() 干净退出(不带 exception),
        prompt_async 返回 None。本方法看到 None 后 clear event + 翻译 KI。

        任务期 Ctrl+C(pt 已退出、raw mode 关闭)走真 SIGINT signal,
        由 _install_sigint_guard_unix 装的 handler 处理,REPL 主循环消费 event。

        Raises:
            EOFError: prompt_async 遇 Ctrl+D。
            KeyboardInterrupt: 空闲期 Ctrl+C(via pt key binding)。
        """
        line = await self._session.prompt_async("> ")
        # prompt_toolkit pop 自己的 SIGINT handler 时不还原 wakeup_fd 链,
        # 必须每次 prompt 退出后重装一遍(前身 spec 2026-05-28 遗产)。
        self._reinstall()
        if line is None:
            # 空闲期 Ctrl+C — pt key binding 已 set cancel_event,pt 干净退出。
            # 谁消费谁 clear:本方法作为空闲期的消费点,负责 clear。
            self._cancel_event.clear()
            raise KeyboardInterrupt
        return line

    def _try_exit_pt_app(self) -> None:
        """真 SIGINT signal 到达时,若 pt app 正在运行则干净退出。

        由信号 handler 经 loop.call_soon_threadsafe 调用(线程安全)。
        任务期 pt 已不在运行,app.exit() 会抛异常 → 静默吞掉,不影响信号路径。
        空闲期 pt 正在等待 read_line → app.exit() 使 prompt_async 返回 None →
        read_line 翻译为 KeyboardInterrupt(与 pt key binding 路径相同的出口)。
        """
        try:
            self._session.app.exit()
        except Exception:
            # pt.app.exit() 在 app 未运行时可能抛;任务期正常情况,静默忽略。
            pass

    @property
    def cancel_event(self) -> asyncio.Event:
        return self._cancel_event

    async def close(self) -> None:
        self._cleanup()


SigintGuard = tuple[Callable[[], None], Callable[[], None]]
"""SIGINT 哨兵句柄:(reinstall, cleanup)。reinstall 每次 prompt 退出后调;
cleanup 在 close() 调。"""


def _install_sigint_guard(
    loop: asyncio.AbstractEventLoop | None,
    cancel_event: asyncio.Event,
    get_pt_app_exit: Callable[[], None] | None = None,
) -> SigintGuard:
    """装 SIGINT 哨兵。Windows stub / Unix 真实现分派。"""
    if sys.platform == "win32":
        return _install_sigint_guard_windows_stub()
    assert loop is not None, "unix path requires a running loop"
    return _install_sigint_guard_unix(loop, cancel_event, get_pt_app_exit=get_pt_app_exit)


def _install_sigint_guard_unix(
    loop: asyncio.AbstractEventLoop,
    cancel_event: asyncio.Event,
    *,
    get_pt_app_exit: Callable[[], None] | None = None,
) -> SigintGuard:
    """Unix 实现:signal.signal + set_wakeup_fd + loop.add_reader 三件套。

    方案三(2026-07-07)后:handler 去分支,一律 `cancel_event.set()`。
    谁在等 event 就是谁的事(任务期:REPL 主循环 asyncio.wait;空闲期:
    pt key binding 路径)。**不再** 调 `signal.default_int_handler` —— 后者
    会让 Python 3.11+ asyncio 底层 cancel main task,污染 anyio scope 契约。

    方式 E(2026-07-08)后:get_pt_app_exit 是 StdinInputSource._try_exit_pt_app
    的引用。真 SIGINT signal 到达时(e.g. `os.kill(pid, SIGINT)` 或 shell 外杀),
    handler 额外 call_soon_threadsafe(get_pt_app_exit) 让 prompt_async 也能被
    打断 —— 与 pt key binding 路径(stdin \x03)出口对齐,空闲期两路都能干净
    翻译为 KeyboardInterrupt。
    """
    rfd, wfd = os.pipe()
    os.set_blocking(rfd, False)
    os.set_blocking(wfd, False)
    old_handler = signal.getsignal(signal.SIGINT)
    old_wakeup_fd = signal.set_wakeup_fd(wfd)

    def handler(signum: int, frame: types.FrameType | None) -> None:
        # 一律 set cancel_event。call_soon_threadsafe 保证跨线程 / 信号
        # 上下文安全(handler 在信号栈里跑,不能直接摸 loop)。
        loop.call_soon_threadsafe(cancel_event.set)
        # 若有 pt app exit 回调(空闲期 prompt_async 还在跑),也一并调 —— 让
        # prompt_async 从 await 里退出,read_line 看到 None 翻译 KI。
        if get_pt_app_exit is not None:
            loop.call_soon_threadsafe(get_pt_app_exit)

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
    """Windows stub:打 RuntimeWarning 不装。

    方案三下 read_line 双等仍会跑,但 cancel_event 永不 set,退化到纯
    prompt_async 直等,行为与本改造前一致。
    """
    import warnings

    warnings.warn(
        "agent-lg REPL 的 SIGINT 守护当前仅在 Unix(macOS / Linux)下完整可用。"
        "已知限制:任务期反复 Ctrl+C 可能触发 asyncio 内部累加并出 traceback。"
        "建议使用 WSL 或单次模式。",
        RuntimeWarning,
        stacklevel=3,
    )
    return (lambda: None), (lambda: None)
