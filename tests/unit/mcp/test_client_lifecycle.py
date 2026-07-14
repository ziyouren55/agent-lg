"""形态① _lifecycle task 生命周期单元测(fake transport,验 task 逻辑,不验 anyio)。

真 anyio 同-task 契约由 tests/integration/mcp/test_lifecycle_task.py 用真 SDK 守护。
此处只验:connect 起 task 且 ready、disconnect join、失败仍 ready(不卡死)、reconnect-safety。

【调整说明】
brief 中的测试假设 `fake_session_factory(fake_session)` 直接作为 session_factory 使用,
但真实 conftest 的 `fake_session_factory` fixture 返回 `(factory, created)` 元组。
因此测试中对需要预置 session 的场景直接用 lambda factory,不使用 fake_session_factory fixture。
"""
from __future__ import annotations

import asyncio

import pytest

from agent_lg.mcp.client import McpClient
from agent_lg.mcp.config import StdioServerConfig
from agent_lg.mcp.types import McpServerStatus


def _cfg() -> StdioServerConfig:
    return StdioServerConfig(command="x", args=[], env={}, enabled=True, timeout=None)


async def test_connect_starts_lifecycle_task_and_reaches_connected(
    make_mcp_tool,
) -> None:
    """connect() 应起 _lifecycle task,连好后 status=connected,task 仍在运行。"""
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM

    fake_session = FakeSession(tools=[make_mcp_tool()])
    fake_cm = FakeTransportCM()
    client = McpClient(
        name="t", config=_cfg(), timeout_default=30,
        session_factory=lambda *a, **k: fake_session,
        transport_factory=lambda _cfg: fake_cm,
    )
    await client.connect()
    assert client.status is McpServerStatus.connected
    assert client._lifecycle_task is not None
    assert not client._lifecycle_task.done()
    await client.disconnect()
    assert client._lifecycle_task is None


async def test_connect_failure_sets_ready_and_does_not_hang() -> None:
    """transport __aenter__ 抛异常 → connect() 不卡死,status=failed,error 非空。"""
    from tests.unit.mcp.conftest import FakeTransportCM

    class BoomCM(FakeTransportCM):
        async def __aenter__(self):  # type: ignore[override]
            raise RuntimeError("transport boom")

    client = McpClient(
        name="t", config=_cfg(), timeout_default=30,
        transport_factory=lambda _cfg: BoomCM(),
    )
    await asyncio.wait_for(client.connect(), timeout=2.0)
    assert client.status is McpServerStatus.failed
    assert client.error is not None


async def test_disconnect_without_connect_is_noop() -> None:
    """未 connect 直接 disconnect 不抛异常(no-op)。"""
    client = McpClient(name="t", config=_cfg(), timeout_default=30)
    await client.disconnect()  # 无异常


async def test_reconnect_drains_previous_task(make_mcp_tool) -> None:
    """第二次 connect() 应先 drain(join)第一个 _lifecycle task,旧 CM 应被 aclose。"""
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM

    cm1, cm2 = FakeTransportCM(), FakeTransportCM()
    s1 = FakeSession(tools=[make_mcp_tool()])
    s2 = FakeSession(tools=[make_mcp_tool(name="v2")])
    cms = iter([cm1, cm2])
    sessions = iter([s1, s2])
    client = McpClient(
        name="t", config=_cfg(), timeout_default=30,
        session_factory=lambda *a, **k: next(sessions),
        transport_factory=lambda _cfg: next(cms),
    )
    await client.connect()
    first_task = client._lifecycle_task
    await client.connect()  # 第二次 connect 应先 drain 第一个 task
    assert first_task is not None and first_task.done()
    assert cm1.exited, "first transport CM 应在 reconnect 时被 aclose"
    await client.disconnect()
