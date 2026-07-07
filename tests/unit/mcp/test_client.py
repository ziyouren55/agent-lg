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


# ---------- call_tool ----------

async def test_call_tool_when_not_connected_raises_tool_error() -> None:
    from agent_lg.errors.types import ToolError
    from agent_lg.mcp.config import StdioServerConfig

    cfg = StdioServerConfig(command="npx")
    client = McpClient(name="fs", config=cfg, timeout_default=60)
    # 未 connect → tools 列表空 → 无法通过 tool 调用触发,
    # 但可以直接调 _call_tool_impl 触发 unavailable 分支
    with pytest.raises(ToolError) as excinfo:
        await client._call_tool_impl("read_file", {"path": "/x"})
    assert "[MCP fs]" in str(excinfo.value)
    assert "unavailable" in str(excinfo.value).lower()


async def test_call_tool_success_returns_formatted_text(
    make_mcp_tool,
) -> None:
    """连上之后, tool 调用应经 format_tool_result 返回 text。"""
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM
    from mcp.types import CallToolResult
    from agent_lg.mcp.config import StdioServerConfig

    ok_result = CallToolResult(
        content=[{"type": "text", "text": "hello world"}], isError=False,
    )
    fake_session = FakeSession(
        tools=[make_mcp_tool(name="echo")],
        tool_result=ok_result,
    )
    fake_cm = FakeTransportCM()

    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="srv",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: fake_cm,
        session_factory=lambda *a, **kw: fake_session,
    )
    await client.connect()
    tools = client.list_tools()
    assert len(tools) == 1

    # 直接调翻译过的 BaseTool 走一遍全链路
    result = await tools[0].ainvoke({"msg": "hi"})
    assert result == "hello world"
    assert fake_session.calls == [("echo", {"msg": "hi"})]

    await client.disconnect()


async def test_call_tool_is_error_raises_tool_error(make_mcp_tool) -> None:
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM
    from mcp.types import CallToolResult
    from agent_lg.errors.types import ToolError
    from agent_lg.mcp.config import StdioServerConfig

    err_result = CallToolResult(
        content=[{"type": "text", "text": "file not found"}], isError=True,
    )
    fake_session = FakeSession(
        tools=[make_mcp_tool(name="read")],
        tool_result=err_result,
    )
    fake_cm = FakeTransportCM()

    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: fake_cm,
        session_factory=lambda *a, **kw: fake_session,
    )
    await client.connect()
    tools = client.list_tools()

    with pytest.raises(ToolError) as excinfo:
        await tools[0].ainvoke({"msg": "x"})
    msg = str(excinfo.value)
    assert "[MCP fs]" in msg
    assert "file not found" in msg

    await client.disconnect()


# ---------- status_snapshot ----------

async def test_status_snapshot_when_connecting() -> None:
    from agent_lg.mcp.config import StdioServerConfig
    from agent_lg.mcp.types import (
        McpServerStatus,
        ServerStateSnapshot,
        TransportKind,
    )

    cfg = StdioServerConfig(command="npx")
    client = McpClient(name="x", config=cfg, timeout_default=60)
    snap = client.status_snapshot()
    assert isinstance(snap, ServerStateSnapshot)
    assert snap.name == "x"
    assert snap.kind is TransportKind.stdio
    assert snap.status is McpServerStatus.connecting
    assert snap.tool_count == 0
    assert snap.error is None
    assert snap.started_at is None


async def test_status_snapshot_when_connected(make_mcp_tool) -> None:
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM
    from agent_lg.mcp.config import StdioServerConfig
    from agent_lg.mcp.types import McpServerStatus, TransportKind

    fake_session = FakeSession(tools=[make_mcp_tool(), make_mcp_tool(name="t2")])
    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: FakeTransportCM(),
        session_factory=lambda *a, **kw: fake_session,
    )
    await client.connect()
    snap = client.status_snapshot()
    assert snap.status is McpServerStatus.connected
    assert snap.tool_count == 2
    assert snap.kind is TransportKind.stdio
    assert snap.started_at is not None
    await client.disconnect()


async def test_status_snapshot_when_failed() -> None:
    from agent_lg.mcp.config import HttpServerConfig
    from agent_lg.mcp.types import McpServerStatus, TransportKind

    class BombSession:
        async def __aenter__(self):
            raise ConnectionError("dns fail")

        async def __aexit__(self, *exc):
            return False

    class DummyCM:
        async def __aenter__(self):
            return ("r", "w")

        async def __aexit__(self, *exc):
            return False

    cfg = HttpServerConfig(url="https://x.example/mcp")
    client = McpClient(
        name="remote",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: DummyCM(),
        session_factory=lambda *a, **kw: BombSession(),
    )
    await client.connect()
    snap = client.status_snapshot()
    assert snap.status is McpServerStatus.failed
    assert snap.kind is TransportKind.http
    assert snap.error is not None and "dns fail" in snap.error
