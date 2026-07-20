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


async def test_disconnect_cancels_lifecycle_stuck_in_initialize() -> None:
    """disconnect() 在 lifecycle 卡在 initialize() 时能在合理时间返回,task 被回收。

    模拟 Bug:子进程起得来但不说 MCP 协议 → initialize() 永不返回。
    旧 disconnect() 只 set _stop(对 park 阶段有效),对卡在 SDK I/O 的 lifecycle 无效,
    导致 await self._lifecycle_task 永久挂死。

    修复:disconnect() 在 set _stop 后调 task.cancel(),asyncio 注入 CancelledError
    中断 initialize(),aclose 在 lifecycle task 内跑完清理,disconnect 完成。
    """
    from tests.unit.mcp.conftest import FakeTransportCM

    hang_event = asyncio.Event()  # 永不 set → initialize 永久阻塞

    class HangSession:
        """initialize() 挂死直到外部 cancel 的假 session。"""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def initialize(self):
            await hang_event.wait()  # 永不返回,直到被 cancel

        async def list_tools(self):
            from types import SimpleNamespace
            return SimpleNamespace(tools=[])

    fake_cm = FakeTransportCM()
    client = McpClient(
        name="hang", config=_cfg(), timeout_default=30,
        session_factory=lambda *a, **k: HangSession(),
        transport_factory=lambda _cfg: fake_cm,
    )

    # connect() 起 lifecycle task;task 会卡在 initialize()
    # 我们不 await connect() 完成(它会等 _ready,而 _ready 只在 initialize 后 set)
    # 而是在后台让 connect 跑,然后直接 disconnect
    connect_task = asyncio.create_task(client.connect())
    # 给 lifecycle task 时间调度起来并进入 initialize
    await asyncio.sleep(0.05)

    # 断言 lifecycle task 在运行中(卡在 initialize)
    assert client._lifecycle_task is not None
    assert not client._lifecycle_task.done()

    # disconnect() 应能在合理时间内返回(不挂死)
    await asyncio.wait_for(client.disconnect(), timeout=2.0)

    # disconnect 后 task 应被回收
    assert client._lifecycle_task is None

    # transport CM 应被 aclose(lifecycle finally/aclose 链跑了)
    assert fake_cm.exited, "lifecycle cancel 后 transport CM 应被 aclose"

    # connect_task 本身也要被取消/完成(lifecycle task 完了 _ready 被 set 兜底)
    # connect() await _ready.wait() 会因 lifecycle finally 里的兜底 set 而返回
    # 不要求它抛异常，只要它最终完成即可
    if not connect_task.done():
        connect_task.cancel()
    try:
        await connect_task
    except (asyncio.CancelledError, Exception):
        pass
