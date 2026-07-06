"""mcp/reconnect.py: exp backoff。"""
from __future__ import annotations

import asyncio

import pytest

from agent_lg.mcp.reconnect import reconnect_with_backoff


async def test_first_attempt_succeeds_returns_true() -> None:
    call_count = 0

    async def ok():
        nonlocal call_count
        call_count += 1

    ok_result = await reconnect_with_backoff(ok)
    assert ok_result is True
    assert call_count == 1


async def test_all_attempts_fail_returns_false() -> None:
    call_count = 0
    sleep_calls: list[float] = []

    async def always_fail():
        nonlocal call_count
        call_count += 1
        raise ConnectionError("nope")

    async def fake_sleep(sec: float) -> None:
        sleep_calls.append(sec)

    result = await reconnect_with_backoff(
        always_fail,
        delays_sec=[1.0, 2.0, 4.0],
        sleep_fn=fake_sleep,
    )
    assert result is False
    # 4 次 attempt (第一次 + 3 次重试),3 次 sleep
    assert call_count == 4
    assert sleep_calls == [1.0, 2.0, 4.0]


async def test_second_attempt_succeeds() -> None:
    call_count = 0

    async def flaky():
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ConnectionError("first fail")

    sleep_calls: list[float] = []

    async def fake_sleep(sec: float) -> None:
        sleep_calls.append(sec)

    result = await reconnect_with_backoff(
        flaky,
        delays_sec=[1.0, 2.0, 4.0],
        sleep_fn=fake_sleep,
    )
    assert result is True
    assert call_count == 2
    assert sleep_calls == [1.0]  # 只 sleep 一次(第一次失败后)


async def test_cancelled_error_propagates() -> None:
    """asyncio.CancelledError 应向上抛,不进入 backoff。"""
    async def cancelled():
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await reconnect_with_backoff(cancelled)


async def test_empty_delays_means_one_attempt() -> None:
    call_count = 0

    async def always_fail():
        nonlocal call_count
        call_count += 1
        raise RuntimeError()

    result = await reconnect_with_backoff(always_fail, delays_sec=[])
    assert result is False
    assert call_count == 1  # 只尝试首次,没重试
