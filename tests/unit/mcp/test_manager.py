"""McpManager: 构造 + start(并行 connect) + stop(并行 disconnect)。

list_tools / list_servers / disable / enable / reload / tail_logs 见后续 task。
"""
from __future__ import annotations

from agent_lg.config.settings import Settings
from agent_lg.mcp.manager import McpManager


def _fake_settings() -> Settings:
    """构造一个绕过 LLM_API_KEY 必填的 Settings。测试用。

    使用直连 anthropic provider：无需 LLM_BASE_URL / LLM_MODEL_PROVIDER。
    值作为构造参数传入（populate_by_name），不碰全局 os.environ——避免
    跨测试污染进程环境（历史上 os.environ.setdefault 泄漏 LLM_API_PROVIDER=anthropic，
    与后续测试的 LLM_MODEL_PROVIDER=openai 撞一致性 validator）。
    """
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        LLM_API_KEY="test-key",
        LLM_API_PROVIDER="anthropic",
    )


class TrackingClient:
    """替代 McpClient,记录 connect/disconnect 调用次序 + 可预设失败。"""

    def __init__(self, name: str, should_fail: bool = False) -> None:
        self.name = name
        self.should_fail = should_fail
        self.connected = False
        self.disconnected = False
        self.connect_order: int | None = None

    async def connect(self):
        if self.should_fail:
            raise ConnectionError(f"{self.name} refused")
        self.connected = True

    async def disconnect(self):
        self.disconnected = True

    def list_tools(self) -> list:
        return []

    @property
    def config(self):
        class _Cfg:
            timeout = None
        return _Cfg()

    @property
    def status(self):
        from agent_lg.mcp.types import McpServerStatus
        if self.should_fail:
            return McpServerStatus.failed
        return McpServerStatus.connected if self.connected else McpServerStatus.connecting


class DelayClient(TrackingClient):
    """connect 带固定延迟，用于验证并行(总耗时≈最慢单个而非相加)。"""

    def __init__(self, name: str, delay: float) -> None:
        super().__init__(name)
        self._delay = delay

    async def connect(self):
        import asyncio
        await asyncio.sleep(self._delay)
        self.connected = True


class HangClient(TrackingClient):
    """connect 永不返回(模拟 stdio 握手 hang)，用于验证连接超时 + disconnect 收尾。"""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.disconnect_called = False

    async def connect(self):
        import asyncio
        await asyncio.Event().wait()  # 永久挂起，直到被 wait_for cancel

    async def disconnect(self):
        self.disconnect_called = True
        self.disconnected = True

    @property
    def status(self):
        # 超时后被 disconnect，从未 connected → failed
        from agent_lg.mcp.types import McpServerStatus
        return McpServerStatus.failed


async def test_manager_start_stop_empty_config(monkeypatch, tmp_path):
    """空配置 → start/stop 是 no-op,不抛。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    manager = McpManager(settings=_fake_settings())
    await manager.start()
    assert manager.servers() == {}
    await manager.stop()


async def test_manager_start_connects_all_enabled(monkeypatch, tmp_path):
    """3 个 enabled server → 全部并行 connect;记录调用。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "a": {"type": "stdio", "command": "npx"},
            "b": {"type": "stdio", "command": "npx"},
            "c": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    created: list[TrackingClient] = []

    def _fake_client_factory(name, config, timeout_default, **kw):
        c = TrackingClient(name)
        created.append(c)
        return c

    manager = McpManager(
        settings=_fake_settings(),
        client_factory=_fake_client_factory,
    )
    await manager.start()

    servers = manager.servers()
    assert set(servers.keys()) == {"a", "b", "c"}
    assert all(c.connected for c in created), (
        "所有 client 都应 connect"
    )
    await manager.stop()
    assert all(c.disconnected for c in created)


async def test_manager_start_single_failure_isolated(monkeypatch, tmp_path):
    """一个 server 连接失败,其他应正常 connect。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "ok": {"type": "stdio", "command": "npx"},
            "bad": {"type": "stdio", "command": "no-such-cmd"},
        }
    }), encoding="utf-8")

    created: dict[str, TrackingClient] = {}

    def _fake_factory(name, config, timeout_default, **kw):
        c = TrackingClient(name, should_fail=(name == "bad"))
        created[name] = c
        return c

    manager = McpManager(
        settings=_fake_settings(),
        client_factory=_fake_factory,
    )
    # start 不应抛,单点失败被 client 内部吞
    await manager.start()

    # 但 TrackingClient.connect 直接 raise;真实 McpClient 会吞 exc + 标 failed
    # 所以这个测的语义是:manager 用 gather(return_exceptions=True)
    # 或类似模式,不让单个 raise 冒到 start()。
    # ok 应 connected,bad 应 failed
    assert created["ok"].connected
    assert not created["bad"].connected  # raise 之后没 set connected
    await manager.stop()


async def test_manager_progress_cb_receives_events(monkeypatch, tmp_path):
    """progress_cb 应被调 3 类事件:start / connected / failed。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "a": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    def _fake_factory(name, config, timeout_default, **kw):
        return TrackingClient(name)

    events: list[tuple[str, str, dict]] = []

    def _cb(ev_type: str, server_name: str, payload: dict) -> None:
        events.append((ev_type, server_name, payload))

    manager = McpManager(
        settings=_fake_settings(),
        client_factory=_fake_factory,
    )
    await manager.start(progress_cb=_cb)
    await manager.stop()

    ev_types = [ev[0] for ev in events]
    # 至少应 emit start 和 connected;顺序由并行决定,但两个都得在
    assert "start" in ev_types
    assert "connected" in ev_types


async def test_manager_disabled_flag_skips_connect(monkeypatch, tmp_path):
    """config 里 enabled=False 的 server → 不 connect,不进 servers()。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "yes": {"type": "stdio", "command": "npx", "enabled": True},
            "no": {"type": "stdio", "command": "npx", "enabled": False},
        }
    }), encoding="utf-8")

    def _fake_factory(name, config, timeout_default, **kw):
        return TrackingClient(name)

    manager = McpManager(
        settings=_fake_settings(),
        client_factory=_fake_factory,
    )
    await manager.start()
    assert set(manager.servers().keys()) == {"yes"}
    await manager.stop()


async def test_manager_progress_cb_receives_failed_event(monkeypatch, tmp_path):
    """failed server 走 connect 异常路径,progress_cb 应收到 failed 事件 + error payload。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "bad": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    def _factory(name, config, timeout_default, **kw):
        return TrackingClient(name, should_fail=True)

    events: list[tuple[str, str, dict]] = []

    def _cb(ev_type: str, server_name: str, payload: dict) -> None:
        events.append((ev_type, server_name, payload))

    manager = McpManager(
        settings=_fake_settings(),
        client_factory=_factory,
    )
    await manager.start(progress_cb=_cb)
    await manager.stop()

    ev_types = [ev[0] for ev in events]
    assert "start" in ev_types
    assert "failed" in ev_types
    # failed payload 应含 error 字段
    failed_event = next(ev for ev in events if ev[0] == "failed")
    assert failed_event[1] == "bad"
    assert "error" in failed_event[2]
    assert failed_event[2]["error"]  # non-empty string


# ---------- list_tools / list_servers ----------


async def test_manager_list_tools_aggregates_from_connected(monkeypatch, tmp_path):
    """list_tools() 聚合所有 client 的 tool 列表。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    from langchain_core.tools import StructuredTool

    def _mk_tool(name: str) -> StructuredTool:
        async def _run(**kw):
            return "ok"
        return StructuredTool.from_function(
            coroutine=_run, name=name, description="fake",
            args_schema={"type": "object", "properties": {}},
        )

    class TrackingClientWithTools(TrackingClient):
        def __init__(self, name, tool_names):
            super().__init__(name)
            self._tools = [_mk_tool(f"mcp__{name}__{tn}") for tn in tool_names]

        def list_tools(self):
            return list(self._tools) if self.connected else []

    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "a": {"type": "stdio", "command": "npx"},
            "b": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    def _factory(name, config, timeout_default, **kw):
        tools = ["read", "write"] if name == "a" else ["ping"]
        return TrackingClientWithTools(name, tools)

    manager = McpManager(
        settings=_fake_settings(),
        client_factory=_factory,
    )
    await manager.start()

    all_tools = manager.list_tools()
    names = sorted(t.name for t in all_tools)
    assert names == [
        "mcp__a__read", "mcp__a__write", "mcp__b__ping"
    ]
    await manager.stop()


async def test_manager_list_tools_skips_failed(monkeypatch, tmp_path):
    """failed server 的 tool 不应出现在 list_tools()。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    from langchain_core.tools import StructuredTool

    class ClientWithMaybeTools(TrackingClient):
        def __init__(self, name, should_fail):
            super().__init__(name, should_fail=should_fail)

        def list_tools(self):
            if not self.connected:
                return []
            async def _r(**kw): return "x"
            return [StructuredTool.from_function(
                coroutine=_r, name=f"mcp__{self.name}__t",
                description="fake",
                args_schema={"type": "object", "properties": {}},
            )]

    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "ok": {"type": "stdio", "command": "npx"},
            "bad": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    def _factory(name, config, timeout_default, **kw):
        return ClientWithMaybeTools(name, should_fail=(name == "bad"))

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    names = sorted(t.name for t in manager.list_tools())
    assert names == ["mcp__ok__t"]
    await manager.stop()


async def test_manager_list_servers_returns_snapshots(monkeypatch, tmp_path):
    """list_servers() 返回每个 client 的 ServerStateSnapshot。"""
    from datetime import datetime, timezone

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "srv": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    from agent_lg.mcp.types import (
        McpServerStatus, ServerStateSnapshot, TransportKind,
    )

    class SnapshotClient(TrackingClient):
        def list_tools(self):
            return []

        def status_snapshot(self) -> ServerStateSnapshot:
            return ServerStateSnapshot(
                name=self.name,
                kind=TransportKind.stdio,
                status=McpServerStatus.connected if self.connected else McpServerStatus.failed,
                tool_count=0,
                error=None,
                started_at=datetime.now(tz=timezone.utc) if self.connected else None,
            )

    def _factory(name, config, timeout_default, **kw):
        return SnapshotClient(name)

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()

    snapshots = manager.list_servers()
    assert len(snapshots) == 1
    assert snapshots[0].name == "srv"
    assert snapshots[0].kind is TransportKind.stdio
    assert snapshots[0].status is McpServerStatus.connected
    await manager.stop()


# ---------- disable / enable / reload ----------


async def test_manager_disable_disconnects_and_marks(monkeypatch, tmp_path):
    """disable('a') 后:client 被 disconnect;_disabled 集合含 a;list_tools 少 a 的部分。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "a": {"type": "stdio", "command": "npx"},
            "b": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    created: dict[str, TrackingClient] = {}

    def _factory(name, config, timeout_default, **kw):
        c = TrackingClient(name)
        created[name] = c
        return c

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    assert created["a"].connected

    await manager.disable("a")
    assert created["a"].disconnected
    # 客户端字典里可能删除,也可能保留但标记 disabled 状态 —— 具体见实现;
    # 但对外 list_tools() 一定不再包括 a 的
    all_tools = manager.list_tools()
    assert all(not t.name.startswith("mcp__a__") for t in all_tools)

    await manager.stop()


async def test_manager_disable_idempotent(monkeypatch, tmp_path):
    """已经 disable 的再 disable 不抛。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {"a": {"type": "stdio", "command": "npx"}}
    }), encoding="utf-8")

    def _factory(name, config, timeout_default, **kw):
        return TrackingClient(name)

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    await manager.disable("a")
    await manager.disable("a")  # 第二次 no-op,不抛
    await manager.stop()


async def test_manager_enable_removes_from_disabled(monkeypatch, tmp_path):
    """enable('a') 后 _disabled 不再含 a;但不自动重连(用户需显式 reload)。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {"a": {"type": "stdio", "command": "npx"}}
    }), encoding="utf-8")

    connect_count = 0

    class CountingClient(TrackingClient):
        async def connect(self):
            nonlocal connect_count
            connect_count += 1
            await super().connect()

    def _factory(name, config, timeout_default, **kw):
        return CountingClient(name)

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    assert connect_count == 1

    await manager.disable("a")
    await manager.enable("a")
    # enable 不主动 connect
    assert connect_count == 1, "enable 不应触发新 connect"

    await manager.stop()


async def test_manager_reload_all_recycles(monkeypatch, tmp_path):
    """reload(None) 应 stop + start,所有 client 重建。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {"a": {"type": "stdio", "command": "npx"}}
    }), encoding="utf-8")

    factory_calls: list[str] = []

    def _factory(name, config, timeout_default, **kw):
        factory_calls.append(name)
        return TrackingClient(name)

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    assert factory_calls == ["a"]

    await manager.reload()
    # reload 应重新建 client
    assert factory_calls == ["a", "a"], "reload 应重新走 factory"
    await manager.stop()


async def test_manager_reload_single_server(monkeypatch, tmp_path):
    """reload('a') 只重启 a,不动 b。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    import json
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "a": {"type": "stdio", "command": "npx"},
            "b": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    factory_calls: list[str] = []

    def _factory(name, config, timeout_default, **kw):
        factory_calls.append(name)
        return TrackingClient(name)

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    # start 建了 a + b
    assert factory_calls == ["a", "b"] or factory_calls == ["b", "a"]

    initial_a_calls = factory_calls.count("a")
    initial_b_calls = factory_calls.count("b")

    await manager.reload("a")
    # a 被重建,b 不变
    assert factory_calls.count("a") == initial_a_calls + 1
    assert factory_calls.count("b") == initial_b_calls

    await manager.stop()


# ---------- tail_logs ----------


async def test_manager_tail_logs_reads_file(monkeypatch, tmp_path):
    """tail_logs 读 logs/mcp/<name>.log 最后 N 行。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    log_dir = tmp_path / "logs" / "mcp"
    log_dir.mkdir(parents=True)
    (log_dir / "fs.log").write_text(
        "\n".join(f"line {i}" for i in range(50)) + "\n",
        encoding="utf-8",
    )

    manager = McpManager(settings=_fake_settings())
    tail = manager.tail_logs("fs", lines=3)
    assert "line 47" in tail
    assert "line 48" in tail
    assert "line 49" in tail
    assert "line 46" not in tail


async def test_manager_tail_logs_missing_file_returns_empty(monkeypatch, tmp_path):
    """log 文件不存在 → 空串,不抛。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    manager = McpManager(settings=_fake_settings())
    assert manager.tail_logs("never-attached", lines=100) == ""


async def test_manager_tail_logs_respects_log_dir_setting(monkeypatch, tmp_path):
    """tail_logs 读的目录应跟随 settings.log_dir(不硬编 'logs/')。

    Settings.log_dir='custom-logs' → 读 <cwd>/custom-logs/mcp/<name>.log。
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LOG_DIR", "custom-logs")
    monkeypatch.chdir(tmp_path)

    # 清 Settings 的 lru_cache(get_settings 有 @lru_cache;这里不用它就绕开了)
    log_dir = tmp_path / "custom-logs" / "mcp"
    log_dir.mkdir(parents=True)
    (log_dir / "srv.log").write_text("hello\n", encoding="utf-8")

    monkeypatch.setenv("LLM_API_KEY", "test")
    from agent_lg.config.settings import Settings
    # _env_file=None：不读仓库 .env（否则其 LLM_API_PROVIDER 等值会漏进来，
    # 与这里的最小配置撞一致性 validator）。LOG_DIR 经 monkeypatch 进 os.environ，
    # pydantic-settings 仍读得到，不受 _env_file=None 影响。
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        LLM_API_KEY="test",
        LLM_API_PROVIDER="anthropic",
    )
    assert settings.log_dir == "custom-logs"

    manager = McpManager(settings=settings)
    assert "hello" in manager.tail_logs("srv", lines=10)


# ---------- anyio task-affinity regression ----------


async def test_manager_start_parallel_then_clean_disconnect(monkeypatch, tmp_path):
    """(原 task-affinity 回归测改写)并行 connect 后所有 server connected，stop 干净断开。

    形态① 后真 anyio task-affinity 契约由 client 各自的 _lifecycle task 保证，
    与"调用者在哪个 task"无关(见 spec 根因分析)。原测断言"同一 client 的
    connect/disconnect 同 asyncio task"守的是形态①前已不存在的约束，且与并行
    (gather 包子 task)冲突。真 anyio 契约由 tests/integration/mcp e2e(真 SDK)守。
    此处改为断言真正关心的:并行 connect 全部成功 + disconnect 全部干净。
    """
    import json

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "a": {"type": "stdio", "command": "npx"},
            "b": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    created: list[TrackingClient] = []

    def _factory(name, config, timeout_default, **kw):
        c = TrackingClient(name)
        created.append(c)
        return c

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    assert all(c.connected for c in created), "并行 connect 应全部成功"

    await manager.stop()
    assert all(c.disconnected for c in created), "stop 应干净断开所有 client"
    assert len(manager.servers()) == 0


async def test_manager_stop_completes_without_cancelled_error(monkeypatch, tmp_path):
    """Regression: stop() must never propagate CancelledError to caller.

    Old code used asyncio.gather(return_exceptions=True), but if the tasks
    were interrupted by cancel scope violations from anyio, the exception
    would still surface (return_exceptions doesn't intercept CancelledError).
    """
    import json

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "a": {"type": "stdio", "command": "npx"},
            "b": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    def _factory(name, config, timeout_default, **kw):
        return TrackingClient(name)

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start()
    # Must complete without propagating exception
    await manager.stop()
    # All servers disconnected
    assert len(manager.servers()) == 0


async def test_manager_start_is_parallel_not_serial(monkeypatch, tmp_path):
    """并行 connect：3 个各 delay 0.2s 的 server，总耗时应 ≈ 0.2s 而非 0.6s。"""
    import json
    import time

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "a": {"type": "stdio", "command": "npx"},
            "b": {"type": "stdio", "command": "npx"},
            "c": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    def _factory(name, config, timeout_default, **kw):
        return DelayClient(name, delay=0.2)

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    t0 = time.monotonic()
    await manager.start()
    elapsed = time.monotonic() - t0
    # 串行会是 ~0.6s；并行 ~0.2s。留足裕度：< 0.45s 即证明并行。
    assert elapsed < 0.45, f"并行 connect 总耗时应 ≈ 单个 delay，实际 {elapsed:.2f}s"
    assert all(c.connected for c in manager.servers().values())
    await manager.stop()


async def test_manager_connect_timeout_marks_failed_and_disconnects(monkeypatch, tmp_path):
    """连接超时：HangClient 超时后标 failed + disconnect 被调(防僵尸)，其他 server 不受影响。"""
    import json

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("MCP_CONNECT_TIMEOUT_SEC", "1")  # 短超时，但字段是 int≥1
    monkeypatch.chdir(tmp_path)
    cfg_dir = tmp_path / ".agent-lg"
    cfg_dir.mkdir()
    (cfg_dir / "mcp.json").write_text(json.dumps({
        "mcpServers": {
            "hang": {"type": "stdio", "command": "npx"},
            "ok": {"type": "stdio", "command": "npx"},
        }
    }), encoding="utf-8")

    created: dict[str, TrackingClient] = {}

    def _factory(name, config, timeout_default, **kw):
        c = HangClient(name) if name == "hang" else TrackingClient(name)
        created[name] = c
        return c

    events: list[tuple[str, str, dict]] = []

    manager = McpManager(settings=_fake_settings(), client_factory=_factory)
    await manager.start(progress_cb=lambda e, n, p: events.append((e, n, p)))

    # hang server：超时 → disconnect 被调 → failed 事件
    assert created["hang"].disconnect_called, "超时后必须 disconnect 收尾防僵尸"
    hang_failed = [e for e in events if e[0] == "failed" and e[1] == "hang"]
    assert hang_failed, "hang server 应发 failed 事件"
    assert "timed out" in hang_failed[0][2].get("error", "").lower()
    # ok server 不受影响
    assert created["ok"].connected
    ok_connected = [e for e in events if e[0] == "connected" and e[1] == "ok"]
    assert ok_connected
    await manager.stop()


async def test_manager_connect_timeout_per_server_override(monkeypatch, tmp_path):
    """config.timeout 覆盖全局连接超时：_connect_timeout_for 优先用 config.timeout。"""
    from agent_lg.mcp.config import StdioServerConfig

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    monkeypatch.chdir(tmp_path)

    manager = McpManager(settings=_fake_settings())
    # 直接测私有 helper：config.timeout=5 → 返回 5.0；=None → 返回全局默认 15.0
    cfg_with = StdioServerConfig(command="npx", args=[], env={}, enabled=True, timeout=5)
    cfg_without = StdioServerConfig(command="npx", args=[], env={}, enabled=True, timeout=None)

    class _Stub:
        def __init__(self, cfg): self.config = cfg
    assert manager._connect_timeout_for(_Stub(cfg_with)) == 5.0
    assert manager._connect_timeout_for(_Stub(cfg_without)) == 15.0
