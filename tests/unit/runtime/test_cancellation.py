"""CancellationToken / current_token / sentinel 单元测试。"""

from __future__ import annotations

import asyncio

import pytest

from agent_lg.runtime.cancellation import (
    CancellationToken,
    _SENTINEL,
    current_token,
)


async def test_token_default_not_cancelled() -> None:
    t = CancellationToken()
    assert t.cancelled is False


async def test_token_cancel_sets_flag() -> None:
    t = CancellationToken()
    t.cancel()
    assert t.cancelled is True


async def test_token_cancel_is_idempotent() -> None:
    t = CancellationToken()
    t.cancel()
    t.cancel()
    assert t.cancelled is True


async def test_token_wait_cancelled_blocks_then_returns() -> None:
    t = CancellationToken()
    waiter = asyncio.create_task(t.wait_cancelled())
    await asyncio.sleep(0)
    assert not waiter.done()
    t.cancel()
    await asyncio.wait_for(waiter, timeout=1.0)


async def test_token_raise_if_cancelled() -> None:
    t = CancellationToken()
    t.raise_if_cancelled()  # 未取消不抛
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        t.raise_if_cancelled()


async def test_sentinel_is_immutable() -> None:
    """sentinel cancel 是 no-op,cancelled 永远 False。"""
    _SENTINEL.cancel()
    assert _SENTINEL.cancelled is False


async def test_current_token_returns_sentinel_when_unset() -> None:
    """没 set ContextVar 时,current_token() 返回 sentinel。

    sentinel 是单例:拿到的对象 cancel 之后再调 current_token() 还是同一个,
    且仍 cancelled=False(验证 sentinel 真的不可变)。
    """
    tok = current_token()
    assert tok.cancelled is False
    tok.cancel()
    assert current_token().cancelled is False


async def test_runtime_package_reexports_cancellation_api() -> None:
    """from agent_lg.runtime import CancellationToken, current_token 应能用。"""
    from agent_lg.runtime import CancellationToken as TokenViaPkg
    from agent_lg.runtime import current_token as current_via_pkg
    from agent_lg.runtime.cancellation import CancellationToken as TokenViaMod
    from agent_lg.runtime.cancellation import current_token as current_via_mod
    assert TokenViaPkg is TokenViaMod
    assert current_via_pkg is current_via_mod
