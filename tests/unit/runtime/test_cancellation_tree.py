"""CancellationToken 父子树契约测试(Phase 2B 分支 B)。

覆盖 `spawn_child()` + WeakSet children + 单向广播 + sentinel 防泄漏。
与既存 `test_cancellation.py` 互补 —— 后者守既有单 token 契约,本文件
守父子树扩展契约。

关联 spec: mydocs/specs/2026-07-08-subagent-design.md §2.2
"""

from __future__ import annotations

import asyncio
import gc

from agent_lg.runtime.cancellation import (
    CancellationToken,
    _SENTINEL,
    _SentinelToken,
)


async def test_spawn_child_basic() -> None:
    """parent.spawn_child() 返回新 token,双方都未 cancel。"""
    parent = CancellationToken()
    child = parent.spawn_child()

    assert isinstance(child, CancellationToken)
    assert child is not parent
    assert parent.cancelled is False
    assert child.cancelled is False


async def test_parent_cancel_broadcasts_to_child() -> None:
    """父 cancel 后 child.cancelled 变 True(广播语义)。"""
    parent = CancellationToken()
    child = parent.spawn_child()

    parent.cancel()

    assert parent.cancelled is True
    assert child.cancelled is True


async def test_child_cancel_does_not_affect_parent() -> None:
    """child cancel 不影响 parent(单向广播)。对应 subagent OOM/timeout 不
    牵连主 agent 的语义。
    """
    parent = CancellationToken()
    child = parent.spawn_child()

    child.cancel()

    assert child.cancelled is True
    assert parent.cancelled is False


async def test_spawn_child_after_parent_cancel_inherits() -> None:
    """父已 cancel 后再 spawn child,child 立即继承 cancelled 状态。"""
    parent = CancellationToken()
    parent.cancel()

    child = parent.spawn_child()

    assert child.cancelled is True


async def test_broadcast_idempotent() -> None:
    """多次 parent.cancel() 不炸,child.cancelled 保持 True。

    验证 `asyncio.Event.set()` 幂等语义在广播层也成立 —— 广播是 for 循环
    调 child.cancel(),而 child.cancel() 内部 event.set() 是幂等的。
    """
    parent = CancellationToken()
    child = parent.spawn_child()

    parent.cancel()
    parent.cancel()  # 第二次不该炸
    parent.cancel()  # 第三次也不该炸

    assert parent.cancelled is True
    assert child.cancelled is True


async def test_multi_level_broadcast() -> None:
    """多级广播:grandchild = parent.spawn_child().spawn_child()。
    parent.cancel() 后 grandchild 也 cancelled。
    """
    parent = CancellationToken()
    child = parent.spawn_child()
    grandchild = child.spawn_child()

    parent.cancel()

    assert parent.cancelled is True
    assert child.cancelled is True
    assert grandchild.cancelled is True


async def test_weakset_gc_releases_child() -> None:
    """WeakSet 让子 token 自然 GC —— drop 局部引用 + gc.collect() 后,
    parent._children 长度回 0。

    这是 spec §2.2 的核心承诺 —— executor 返回后 child 局部变量释放,
    父 children 里自然消失,不需要显式 remove_child。
    """
    parent = CancellationToken()
    child = parent.spawn_child()

    assert len(parent._children) == 1

    del child
    gc.collect()

    assert len(parent._children) == 0


async def test_sentinel_spawn_child_returns_new_sentinel() -> None:
    """_SENTINEL.spawn_child() 返回新 _SentinelToken 实例(不是 CancellationToken)。

    语义:sentinel 的"子"仍是 sentinel —— 永不 cancel,cancel() no-op。
    """
    child = _SENTINEL.spawn_child()

    assert isinstance(child, _SentinelToken)
    assert child is not _SENTINEL  # 新实例,不是同一 singleton
    assert child.cancelled is False

    # sentinel 子 cancel 也是 no-op
    child.cancel()
    assert child.cancelled is False


async def test_sentinel_children_stays_empty() -> None:
    """多次 _SENTINEL.spawn_child() 后 _SENTINEL._children 长度仍为 0。

    _SENTINEL 是全局单例永不 GC —— 若 spawn_child 走父类路径 add 到
    _children,会累积泄漏。override 后 spawn_child 不 add,children 永空。
    """
    _SENTINEL.spawn_child()
    _SENTINEL.spawn_child()
    _SENTINEL.spawn_child()

    assert len(_SENTINEL._children) == 0
