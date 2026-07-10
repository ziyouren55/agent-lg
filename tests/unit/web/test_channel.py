"""每会话事件通道：publish/subscribe 顺序 + close 语义。"""

from __future__ import annotations

import asyncio

import pytest

from agent_lg.web.channel import EventChannel
from agent_lg.web.frames import AnswerDeltaFrame, DoneFrame


def _delta(seq: int) -> AnswerDeltaFrame:
    return AnswerDeltaFrame(session_id="s1", seq=seq, text=f"t{seq}")


@pytest.mark.asyncio
async def test_publish_then_subscribe_preserves_order() -> None:
    ch = EventChannel()
    await ch.publish(_delta(0))
    await ch.publish(_delta(1))
    await ch.close()

    got = [f async for f in ch.subscribe()]
    assert [f.seq for f in got] == [0, 1]


@pytest.mark.asyncio
async def test_close_ends_subscription() -> None:
    ch = EventChannel()
    await ch.publish(DoneFrame(session_id="s1", seq=0))
    await ch.close()
    got = [f async for f in ch.subscribe()]
    assert len(got) == 1
    assert got[0].type == "done"


@pytest.mark.asyncio
async def test_concurrent_producer_consumer() -> None:
    """生产者与消费者并发：消费者按序收到所有帧后随 close 结束。"""
    ch = EventChannel()
    received: list[int] = []

    async def consume() -> None:
        async for f in ch.subscribe():
            received.append(f.seq)

    async def produce() -> None:
        for i in range(5):
            await ch.publish(_delta(i))
            await asyncio.sleep(0)
        await ch.close()

    await asyncio.gather(consume(), produce())
    assert received == [0, 1, 2, 3, 4]
