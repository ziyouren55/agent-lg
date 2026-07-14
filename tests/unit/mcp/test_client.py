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

    async def _no_sleep(_sec: float) -> None:
        return None

    client = McpClient(
        name="remote",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: DummyCM(),
        session_factory=lambda *a, **kw: BombSession(),
        reconnect_sleep_fn=_no_sleep,
    )
    await client.connect()
    snap = client.status_snapshot()
    assert snap.status is McpServerStatus.failed
    assert snap.kind is TransportKind.http
    # After backoff, error is a generic "connection failed after retries" summary;
    # the specific "dns fail" text appears in the warning log but not in snap.error.
    assert snap.error is not None


# ---------- Roots handler 装配(Plan B Task 0) ----------

async def test_client_connect_registers_roots_handler(make_mcp_tool) -> None:
    """connect() 应向 session 注册 roots/list handler,返回 [file://<cwd>]。

    FakeSession.set_roots_handler 接受 sync callable,立刻调一次,
    把结果存到 registered_roots — 测试在这里断言。
    """
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM
    from agent_lg.mcp.config import StdioServerConfig

    session = FakeSession(tools=[make_mcp_tool()])
    cm = FakeTransportCM()
    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: cm,
        session_factory=lambda *a, **kw: session,
    )
    await client.connect()

    assert getattr(session, "registered_roots", None) is not None, (
        "connect() 应向 session 注册 roots handler"
    )
    roots = session.registered_roots  # list[str],file:// URI 格式
    assert len(roots) == 1
    assert roots[0].startswith("file://")
    await client.disconnect()


async def test_client_connect_remote_uses_reconnect_backoff(make_mcp_tool) -> None:
    """Remote transport(http)首连失败时应走 reconnect_with_backoff 3 次重试。

    FlakyCM 第 1/2 次 __aenter__ 抛 ConnectionError,第 3 次成功。
    验证 client.status 最终 connected。
    """
    from tests.unit.mcp.conftest import FakeSession
    from agent_lg.mcp.config import HttpServerConfig

    attempt = {"n": 0}

    class FlakyCM:
        async def __aenter__(self):
            attempt["n"] += 1
            if attempt["n"] <= 2:
                raise ConnectionError(f"flaky attempt {attempt['n']}")
            return ("r", "w")

        async def __aexit__(self, *exc):
            return False

    cfg = HttpServerConfig(url="https://x.example/mcp")
    fake_session = FakeSession(tools=[make_mcp_tool()])

    async def _no_sleep(_sec: float) -> None:
        return None

    client = McpClient(
        name="remote",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: FlakyCM(),
        session_factory=lambda *a, **kw: fake_session,
        reconnect_sleep_fn=_no_sleep,
    )
    await client.connect()
    assert client.status is McpServerStatus.connected
    assert attempt["n"] == 3, f"应重试到第 3 次成功,实际 {attempt['n']}"
    await client.disconnect()


async def test_client_stdio_transport_no_reconnect(make_mcp_tool) -> None:
    """stdio transport 首连失败 → 直接 failed,不走 backoff。"""
    from agent_lg.mcp.config import StdioServerConfig

    attempt = {"n": 0}

    class DeadCM:
        async def __aenter__(self):
            attempt["n"] += 1
            raise FileNotFoundError("no such command")

        async def __aexit__(self, *exc):
            return False

    cfg = StdioServerConfig(command="does-not-exist")

    async def _no_sleep(_sec: float) -> None:
        return None

    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: DeadCM(),
        session_factory=lambda *a, **kw: None,
        reconnect_sleep_fn=_no_sleep,
    )
    await client.connect()
    assert client.status is McpServerStatus.failed
    assert attempt["n"] == 1, f"stdio 不应重试,实际尝试 {attempt['n']} 次"
    await client.disconnect()


async def test_client_disconnect_sets_status_disabled(make_mcp_tool) -> None:
    """clean disconnect 后 status 应语义化为 disabled。

    这样 /mcp list 能区分"运行时被 disable"和"failed"和"从未 connect"。
    """
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM
    from agent_lg.mcp.config import StdioServerConfig

    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: FakeTransportCM(),
        session_factory=lambda *a, **kw: FakeSession(tools=[make_mcp_tool()]),
    )
    await client.connect()
    assert client.status is McpServerStatus.connected
    await client.disconnect()
    assert client.status is McpServerStatus.disabled, (
        f"disconnect 后 status 应为 disabled,实际 {client.status}"
    )


async def test_client_connect_passes_list_roots_callback_to_session_factory(
    make_mcp_tool,
) -> None:
    """Production path: session_factory should receive list_roots_callback kwarg
    that, when invoked, yields a ListRootsResult with [file://<cwd>] as a Root.
    """
    from tests.unit.mcp.conftest import FakeSession, FakeTransportCM
    from agent_lg.mcp.config import StdioServerConfig

    captured_kwargs: dict = {}

    def _capturing_factory(read, write, **kwargs):
        captured_kwargs.update(kwargs)
        return FakeSession(tools=[make_mcp_tool()])

    cfg = StdioServerConfig(command="npx")
    client = McpClient(
        name="fs",
        config=cfg,
        timeout_default=60,
        transport_factory=lambda _c: FakeTransportCM(),
        session_factory=_capturing_factory,
    )
    await client.connect()

    # Real SDK path: list_roots_callback MUST be present. mcp.types is a
    # hard dep (pyproject: mcp>=1.0), so the "SDK not importable" fallback
    # in _build_roots_callback should never fire in-repo. Keep this strict
    # so a future SDK repackaging that hides ListRootsResult / Root fails
    # loudly instead of vacuously passing.
    cb = captured_kwargs.get("list_roots_callback")
    assert cb is not None, (
        "list_roots_callback missing; _build_roots_callback returned None. "
        "mcp.types.ListRootsResult / Root import likely failed."
    )
    result = await cb(None)  # context arg not used by our handler
    # result is ListRootsResult; .roots is list[Root]
    roots = result.roots
    assert len(roots) == 1
    # Root.uri is pydantic FileUrl; str() gives the string form
    uri = str(roots[0].uri)
    assert uri.startswith("file://")

    await client.disconnect()


# ---------- remote 重连 transport 泄漏回归测 ----------

async def test_remote_retry_failed_transport_is_closed_not_leaked(make_mcp_tool) -> None:
    """回归测:remote transport __aenter__ 成功但后续步骤(initialize)失败时,
    失败那次的 transport 应在重试前被立即关闭,不累积僵尸 transport。

    Bug 场景(修复前):_enter_connection 把 transport 直接 enter 进共享的
    lifecycle stack;若 initialize() 抛,transport 停留在 stack 里不关,
    下一次重试叠一个新 transport——僵尸 transport 只在最终 disconnect 才清。

    验证方法:
    - 每次工厂调用返回独立的可追踪 FakeTransportCM 实例
    - FailingInitSession:前 N 次 initialize 抛,第 N+1 次成功
    - 断言:第 1/2 次 transport CM 在 client 连好(connect() 返回)时已 exited
    - 断言:最终 status=connected,disconnect 后成功那次 transport 也 exited
    """
    from tests.unit.mcp.conftest import FailingInitSession, FakeTransportCM
    from agent_lg.mcp.config import HttpServerConfig

    # 每次调用 transport_factory 返回一个新的可追踪实例
    transport_instances: list[FakeTransportCM] = []

    def _transport_factory(_config):
        cm = FakeTransportCM()
        transport_instances.append(cm)
        return cm

    # session_factory 每次返回新 FailingInitSession:前 2 次 initialize 失败
    # 总共会被调用 3 次;第 1/2 次 initialize 抛,第 3 次成功
    session_call_count = {"n": 0}
    ok_session = FailingInitSession(tools=[make_mcp_tool()], fail_times=0)
    fail_sessions = [
        FailingInitSession(tools=[], fail_times=1),  # 第 1 次调用:initialize 抛
        FailingInitSession(tools=[], fail_times=1),  # 第 2 次调用:initialize 抛
    ]

    def _session_factory(*args, **kwargs):
        n = session_call_count["n"]
        session_call_count["n"] += 1
        if n < len(fail_sessions):
            return fail_sessions[n]
        return ok_session

    cfg = HttpServerConfig(url="https://x.example/mcp")

    async def _no_sleep(_sec: float) -> None:
        return None

    client = McpClient(
        name="remote",
        config=cfg,
        timeout_default=60,
        transport_factory=_transport_factory,
        session_factory=_session_factory,
        reconnect_sleep_fn=_no_sleep,
    )

    await client.connect()

    # 连接成功后应有 3 次 transport 实例(对应 3 次 _enter_connection 尝试)
    assert len(transport_instances) == 3, (
        f"应重试 3 次,实际创建 {len(transport_instances)} 个 transport"
    )

    # 关键断言:失败的前两次 transport 在 connect() 返回时就应已被 aclose
    # (修复前:它们还留在共享 stack 里,exited=False → 证明泄漏)
    assert transport_instances[0].exited, (
        "第 1 次失败 transport 应在重试前立即被 aclose(修复前此断言失败→证明泄漏)"
    )
    assert transport_instances[1].exited, (
        "第 2 次失败 transport 应在重试前立即被 aclose(修复前此断言失败→证明泄漏)"
    )

    # 成功的第 3 次 transport 此时应仍 open(连接活着)
    assert transport_instances[2].entered and not transport_instances[2].exited, (
        "第 3 次(成功)transport 应在 disconnect 前保持 open"
    )

    assert client.status is McpServerStatus.connected

    await client.disconnect()

    # disconnect 后成功那次 transport 也应被关闭
    assert transport_instances[2].exited, (
        "disconnect 后成功的 transport 应被 aclose"
    )
