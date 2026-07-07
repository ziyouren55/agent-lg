"""mcp/client.py: McpClient 生命周期(connect / list_tools / disconnect)。

call_tool + status_snapshot 见 Task 11 追加。
"""
from __future__ import annotations

import pytest

from agent_lg.mcp.client import McpClient
from agent_lg.mcp.config import StdioServerConfig
from agent_lg.mcp.types import McpServerStatus


def _make_transport_factory(cm):
    """返回一个 factory 函数,忽略 config 参数,恒返回给定 cm。"""

    def _factory(config):
        return cm

    return _factory


def _make_session_factory(session):
    """返回一个 factory 函数,忽略入参,恒返回给定 session (它已经是 async CM)。"""

    def _factory(*args, **kwargs):
        return session

    return _factory


async def test_client_initial_state_is_connecting() -> None:
    cfg = StdioServerConfig(command="npx")
    client = McpClient(name="fs", config=cfg, timeout_default=60)
    assert client.status is McpServerStatus.connecting
    assert client.list_tools() == []


async def test_client_connect_success(make_mcp_tool, fake_session_factory) -> None:
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM

    mcp_tool = make_mcp_tool(name="read_file")
    fake_session = FakeSession(tools=[mcp_tool])
    fake_cm = FakeTransportCM()

    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=_make_transport_factory(fake_cm),
        session_factory=_make_session_factory(fake_session),
    )
    await client.connect()

    assert client.status is McpServerStatus.connected
    assert fake_cm.entered
    assert fake_session.initialized
    tools = client.list_tools()
    assert len(tools) == 1
    assert tools[0].name == "mcp__fs__read_file"

    await client.disconnect()


async def test_client_connect_failure_sets_failed_and_records_error() -> None:
    from tests.unit.mcp.conftest import FakeTransportCM

    class BombSession:
        async def __aenter__(self):
            raise ConnectionError("boom")

        async def __aexit__(self, *exc):
            return False

    fake_cm = FakeTransportCM()
    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=_make_transport_factory(fake_cm),
        session_factory=_make_session_factory(BombSession()),
    )
    await client.connect()  # 不 raise;记 failed
    assert client.status is McpServerStatus.failed
    assert client.error is not None
    assert "boom" in client.error
    assert client.list_tools() == []


async def test_client_disconnect_after_connect_is_idempotent(
    make_mcp_tool, fake_session_factory,
) -> None:
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM

    fake_session = FakeSession(tools=[make_mcp_tool()])
    fake_cm = FakeTransportCM()
    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs", config=cfg, timeout_default=60,
        transport_factory=_make_transport_factory(fake_cm),
        session_factory=_make_session_factory(fake_session),
    )
    await client.connect()
    await client.disconnect()
    # 再次 disconnect 不该抛
    await client.disconnect()
    assert fake_cm.exited


async def test_client_disconnect_without_connect_is_noop() -> None:
    cfg = StdioServerConfig(command="npx")
    client = McpClient(name="fs", config=cfg, timeout_default=60)
    await client.disconnect()  # 应无异常


async def test_client_reconnect_closes_previous_stack(make_mcp_tool) -> None:
    """Calling connect() twice should aclose the previous stack before opening a new one."""
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM

    cm1 = FakeTransportCM()
    session1 = FakeSession(tools=[make_mcp_tool()])
    cm2 = FakeTransportCM()
    session2 = FakeSession(tools=[make_mcp_tool(name="v2")])

    cfg = StdioServerConfig(command="npx")

    # Return different transport / session per connect() call
    call_count = {"n": 0}
    def transport_fac(_c):
        call_count["n"] += 1
        return cm1 if call_count["n"] == 1 else cm2
    session_call = {"n": 0}
    def session_fac(*a, **kw):
        session_call["n"] += 1
        return session1 if session_call["n"] == 1 else session2

    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=transport_fac,
        session_factory=session_fac,
    )
    await client.connect()
    assert cm1.entered and not cm1.exited

    # Second connect should aclose cm1 before entering cm2
    await client.connect()
    assert cm1.exited, "first transport CM should have been aclose'd on reconnect"
    assert cm2.entered and not cm2.exited

    await client.disconnect()
