"""Remote transport 断线重连:指数退避纯函数。

Stdio 不用重连(子进程死了就死了,重启是 manager 层的重装配)。
"""
from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable

_logger = logging.getLogger(__name__)


async def reconnect_with_backoff(
    connect_fn: Callable[[], Awaitable[None]],
    *,
    delays_sec: list[float] | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> bool:
    """按 delays_sec 时序重试 connect_fn。

    - 首次尝试后每次失败等 delays_sec[i] 秒再试
    - 首次成功 → 返回 True(不 sleep)
    - 全部失败 → 返回 False(caller 处理:通常标 failed)
    - asyncio.CancelledError 向上抛(不吃 cancel)
    - 其他异常 → 记 warning 后走 backoff 循环
    """
    if delays_sec is None:
        delays_sec = [1.0, 2.0, 4.0]

    attempt = 0
    total_attempts = len(delays_sec) + 1  # 首次 + 重试次数

    while attempt < total_attempts:
        try:
            await connect_fn()
            return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _logger.warning(
                "mcp reconnect attempt %d/%d failed: %s",
                attempt + 1, total_attempts, exc,
            )
            attempt += 1
            if attempt < total_attempts:
                await sleep_fn(delays_sec[attempt - 1])

    return False
