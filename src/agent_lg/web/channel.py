"""每会话事件通道（spec §2.3，Q7-A）。

一版：单订阅 asyncio.Queue。生产者（driver 协程）publish，消费者（SSE 端点）
subscribe 取帧。二版原地扩多订阅 broadcaster + from_seq 回放，接口不变。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from agent_lg.web.frames import Frame

# 流终止哨兵。publish 用户帧，close 发此对象让 subscribe 迭代结束。
_SENTINEL = object()


class EventChannel:
    """一版单订阅事件通道。"""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[object] = asyncio.Queue()
        self._closed = False

    async def publish(self, frame: Frame) -> None:
        """发布帧到通道。"""
        await self._queue.put(frame)

    async def close(self) -> None:
        """关闭通道，让 subscribe 迭代结束。"""
        if not self._closed:
            self._closed = True
            await self._queue.put(_SENTINEL)

    async def subscribe(self) -> AsyncIterator[Frame]:
        """一版单消费者从 Queue 取帧，遇哨兵结束。"""
        while True:
            item = await self._queue.get()
            if item is _SENTINEL:
                return
            yield item  # type: ignore[misc]
