"""McpManager: 构造 + start(并行 connect) + stop(并行 disconnect)。

list_tools / list_servers / disable / enable / reload / tail_logs 见后续 task。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.config.settings import Settings
from agent_lg.mcp.manager import McpManager


def _fake_settings() -> Settings:
    """构造一个绕过 LLM_API_KEY 必填的 Settings。测试用。

    使用直连 anthropic provider：无需 LLM_BASE_URL / LLM_MODEL_PROVIDER。
    """
    import os
    os.environ.setdefault("LLM_API_KEY", "test-key")
    os.environ.setdefault("LLM_API_PROVIDER", "anthropic")
    return Settings(_env_file=None)  # type: ignore[call-arg]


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
    def status(self):
        from agent_lg.mcp.types import McpServerStatus
        if self.should_fail:
            return McpServerStatus.failed
        return McpServerStatus.connected if self.connected else McpServerStatus.connecting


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
