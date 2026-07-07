"""StdinInputSource: prompt_toolkit + SIGINT guard 的 CLI 实现。

方案三(2026-07-07)后:
- SIGINT handler 去分支,一律 `cancel_event.set()` —— 不再调
  `signal.default_int_handler`(后者会让 Python 3.11+ 的 asyncio event
  loop 给 main task 打 cancel 标记,污染 anyio scope 契约)。
- `read_line` 内部 `asyncio.wait([prompt_task, cancel_task], FIRST_COMPLETED)`
  双等;cancel_event 先到 → `self._session.app.exit()` 让 pt 干净还原
  raw mode → `raise KeyboardInterrupt` 翻译到与旧契约一致的上层入口。

关联文档:
- 前身设计 `mydocs/specs/2026-05-28-sigint-guard-design.md` 三件套完全保留
  (`signal.signal` + `signal.set_wakeup_fd` + `loop.add_reader`)
- 方案三设计 `mydocs/specs/2026-07-07-sigint-guard-cancel-event-design.md`
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import types
from collections.abc import Callable

from prompt_toolkit import PromptSession


class StdinInputSource:
    """实现 InputSource Protocol。

    构造装 sigint guard、起 PromptSession;close 还原 sigint + 关 pipe。
    """

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        bottom_toolbar: Callable[[], object] | None = None,
    ) -> None:
        # bottom_toolbar 是 prompt_toolkit 的同步 callable, 每次 redraw 调一次,
        # 返回 str / FormattedText / list[(style, text)]; None 时 pt 不渲染底栏.
        # 取值要 SYNC: 不能 await —— 调用方需在 turn 结束时把数据塞进闭包能读的位置.
        self._session: PromptSession[str] = PromptSession(bottom_toolbar=bottom_toolbar)
        self._cancel_event = asyncio.Event()
        self._reinstall, self._cleanup = _install_sigint_guard(
            loop=loop,
            cancel_event=self._cancel_event,
        )

    async def read_line(self) -> str:
        """读一行用户输入,双等 prompt vs cancel_event。

        cancel_event 先到 → self._session.app.exit() 干净还原 pt 的终端 raw
        mode → raise KeyboardInterrupt(与旧契约一致,上层 REPL 主循环仍走
        `except KeyboardInterrupt` 分支)。

        谁消费谁 clear:cancel_event 在本方法内 clear,避免下一轮 read_line
        误吃残留。

        Raises:
            EOFError: prompt_async 遇 Ctrl+D。
            KeyboardInterrupt: cancel_event 先到(SIGINT / 未来 Web 取消按钮)。
        """
        prompt_task = asyncio.create_task(
            self._session.prompt_async("> "),
            name="stdin-prompt",
        )
        cancel_task = asyncio.create_task(
            self._cancel_event.wait(),
            name="stdin-cancel-waiter",
        )
        try:
            done, _pending = await asyncio.wait(
                [prompt_task, cancel_task],
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            # 无论如何都要重装 sigint handler(prompt_toolkit pop 时会抹掉
            # wakeup_fd 链)。放 finally 里保证异常路径也重装。
            self._reinstall()

        if cancel_task in done:
            # cancel_event 先到 —— 空闲期 SIGINT / Web 取消按钮。
            # 顺序:先 clear event(即使 app.exit 抛异常,event 也不残留)
            #      → app.exit() 走 pt 公开退出入口 → prompt_task.cancel 兜底
            #      → 翻译 KI 给上层。
            self._cancel_event.clear()
            try:
                self._session.app.exit()
            except Exception:
                # pt.app.exit 极端情况下(app 尚未 run)可能抛;吞掉,
                # 下面 prompt_task.cancel 兜底。
                pass
            if not prompt_task.done():
                prompt_task.cancel()
            # 等 prompt_task 收尾;收尾里任何异常(含 CancelledError)一律吞 ——
            # 我们只关心终端 raw mode 已还原。
            try:
                await prompt_task
            except BaseException:
                pass
            raise KeyboardInterrupt

        # prompt 正常完成(含 EOFError)—— cancel_task 挂着,取消它。
        cancel_task.cancel()
        try:
            await cancel_task
        except asyncio.CancelledError:
            pass
        # prompt_task.result() 会重抛 EOFError(如果是 EOF)或返回字符串。
        # EOFError 自然冒到 REPL 主循环的 except EOFError 分支。
        return prompt_task.result()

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
) -> SigintGuard:
    """装 SIGINT 哨兵。Windows stub / Unix 真实现分派。"""
    if sys.platform == "win32":
        return _install_sigint_guard_windows_stub()
    assert loop is not None, "unix path requires a running loop"
    return _install_sigint_guard_unix(loop, cancel_event)


def _install_sigint_guard_unix(
    loop: asyncio.AbstractEventLoop,
    cancel_event: asyncio.Event,
) -> SigintGuard:
    """Unix 实现:signal.signal + set_wakeup_fd + loop.add_reader 三件套。

    方案三(2026-07-07)后:handler 去分支,一律 `cancel_event.set()`。
    谁在等 event 就是谁的事(任务期:REPL 主循环 asyncio.wait;空闲期:
    read_line 双等)。**不再** 调 `signal.default_int_handler` —— 后者
    会让 Python 3.11+ asyncio 底层 cancel main task,污染 anyio scope 契约。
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
