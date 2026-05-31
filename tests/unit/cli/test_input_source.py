"""InputSource Protocol 契约测试。

Protocol 是结构化子类——任何提供 read_line/cancel_event/close 三件套的类
都该 isinstance 通过。这里用一个最小 mock 类验证。
"""

from __future__ import annotations

import asyncio

from agent_lg.cli.input_source import InputSource


class _MinimalSource:
    """最小可行 InputSource，只验 Protocol 能匹配。"""

    def __init__(self) -> None:
        self._cancel = asyncio.Event()

    async def read_line(self) -> str:
        return ""

    @property
    def cancel_event(self) -> asyncio.Event:
        return self._cancel

    async def close(self) -> None:
        return None


def test_minimal_source_is_input_source() -> None:
    src = _MinimalSource()
    assert isinstance(src, InputSource)


async def test_input_source_cancel_event_is_asyncio_event() -> None:
    src = _MinimalSource()
    assert isinstance(src.cancel_event, asyncio.Event)
    src.cancel_event.set()
    assert src.cancel_event.is_set()
