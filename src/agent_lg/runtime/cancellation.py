"""Token-based cancellation primitive.

设计:薄包装 asyncio.Event。token.cancel() 不可逆,set flag 后只能弃用。
sentinel token 是个永不 cancel 的 dummy,给"没人 set ContextVar 时"
当兜底,避免工具/节点写 None check。

跟 task.cancel() 互不替代——task.cancel 走 await 边界硬中断,token 走
工具自愿轮询的协作式取消。两条路径并存,都靠 REPL SIGINT handler 触发。
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar


class CancellationToken:
    """一次性取消标记。cancel() 不可逆。

    协作式工具检查 `cancelled` 决定是否提前退出。`wait_cancelled()` 给
    需要 race 的场景(asyncio.wait FIRST_COMPLETED)。`raise_if_cancelled`
    给"在轮询点直接抛 CancelledError"的写法。
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    async def wait_cancelled(self) -> None:
        """阻塞直到 cancel() 被调。

        主要用法是 asyncio.wait(..., FIRST_COMPLETED) 这类 race 场景。
        注意:sentinel token 永不 cancel,直接 await sentinel.wait_cancelled()
        会永久挂起——只在 race 场景下用才安全。
        """
        await self._event.wait()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise asyncio.CancelledError()


class _SentinelToken(CancellationToken):
    """永不 cancel 的 dummy。cancel() 是 no-op,cancelled 永远 False。

    给 current_token() 当兜底——保证工具/节点拿到的永远是真对象,
    不需要写 `if token is not None` 这类 None check。
    """

    def cancel(self) -> None:
        return  # 故意 no-op

    @property
    def cancelled(self) -> bool:
        return False


_SENTINEL: CancellationToken = _SentinelToken()

_current_token: ContextVar[CancellationToken] = ContextVar(
    "agent_lg.runtime.current_token", default=_SENTINEL
)


def current_token() -> CancellationToken:
    """工具/节点拿当前 token。没 set 过返回 sentinel(永不 cancel)。"""
    return _current_token.get()


def _set_current_token(token: CancellationToken) -> None:
    """runtime 内部用,正常代码不该直接调。"""
    _current_token.set(token)
