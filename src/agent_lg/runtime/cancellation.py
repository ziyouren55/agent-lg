"""Token-based cancellation primitive.

设计:薄包装 asyncio.Event。token.cancel() 不可逆,set flag 后只能弃用。
sentinel token 是个永不 cancel 的 dummy,给"没人 set ContextVar 时"
当兜底,避免工具/节点写 None check。

跟 task.cancel() 互不替代——task.cancel 走 await 边界硬中断,token 走
工具自愿轮询的协作式取消。两条路径并存,都靠 REPL SIGINT handler 触发。
"""

from __future__ import annotations

import asyncio
import weakref
from contextvars import ContextVar


class CancellationToken:
    """一次性取消标记。cancel() 不可逆。

    协作式工具检查 `cancelled` 决定是否提前退出。`wait_cancelled()` 给
    需要 race 的场景(asyncio.wait FIRST_COMPLETED)。`raise_if_cancelled`
    给"在轮询点直接抛 CancelledError"的写法。

    Phase 2B 分支 B(2026-07-08) 起:支持 `spawn_child()` 派生子 token,
    父 cancel 广播到 children(WeakSet 让子自然 GC,无循环引用)。用于
    subagent worker 独立取消上下文 —— 父可级联取消所有 worker,worker
    内部 cancel 不影响父。设计见 mydocs/specs/2026-07-08-subagent-design.md §2.2。
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()
        # 子 token 集合。WeakSet 让子在其局部引用释放后自然 GC —— 无需
        # 显式 remove_child。父 cancel 时快照(list(...))防迭代中变动。
        self._children: weakref.WeakSet[CancellationToken] = weakref.WeakSet()

    def cancel(self) -> None:
        """幂等 set + 广播到所有子 token。

        广播用 list(self._children) 快照防迭代中 WeakSet 变动(比如 child
        cancel 触发的 async callback 又派生新 grandchild)。多次调用等价 ——
        asyncio.Event.set() 幂等,children 迭代对已 cancel 的 child 也 no-op。
        """
        self._event.set()
        for child in list(self._children):
            child.cancel()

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

    def spawn_child(self) -> "CancellationToken":
        """派生子 token。父 cancel 后 spawn 的子立即继承 cancelled 状态。

        用法:subagent executor 里 `child_token = current_token().spawn_child()`,
        然后把 child_token 注入子 turn。父级 cancel 广播到子,子内部 cancel
        不影响父(单向广播;对应 subagent OOM/timeout 不牵连主 agent 的语义)。

        WeakSet 契约:child 在局部引用释放后自然 GC,parent._children 里
        自然消失。executor 返回后 child 局部变量释放,无需显式 remove。
        """
        child = CancellationToken()
        if self.cancelled:
            child.cancel()  # 已 cancel 的父生的子立即继承
        self._children.add(child)
        return child


class _SentinelToken(CancellationToken):
    """永不 cancel 的 dummy。cancel() 是 no-op,cancelled 永远 False。

    给 current_token() 当兜底——保证工具/节点拿到的永远是真对象,
    不需要写 `if token is not None` 这类 None check。

    Phase 2B 分支 B(2026-07-08) 起:override `spawn_child()` 返回**新**
    `_SentinelToken` 实例,**不 add 到 self._children`。理由:sentinel 是
    全局单例永不 GC,若走父类 add(self._children, child) 路径,_children
    只增不减累积到进程结束(内存泄漏)。语义也对 —— sentinel 本身永不
    cancel,其"子"也无需被广播;返回新 _SentinelToken 让子也具备
    "永不 cancel" 语义。
    """

    def cancel(self) -> None:
        return  # 故意 no-op

    @property
    def cancelled(self) -> bool:
        return False

    def spawn_child(self) -> "_SentinelToken":
        # 返回新 sentinel 实例(每次新建即可,sentinel 无状态且 __init__ 便宜),
        # 不 add 到 self._children —— 防全局单例累积泄漏(sentinel 永不 GC)。
        return _SentinelToken()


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
