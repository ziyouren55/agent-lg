"""slash /mcp 系列命令。"""
from __future__ import annotations

from datetime import datetime, timezone
from io import StringIO
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.console import Console


def _fake_repl(manager=None):
    """造一个最小的 repl mock,只提供 console + _mcp_manager。"""
    repl = MagicMock()
    repl.console = Console(file=StringIO(), force_terminal=True, width=120)
    repl._mcp_manager = manager
    return repl


async def test_slash_mcp_no_manager_prints_disabled_msg():
    """--no-mcp 场景 → /mcp 输出 'disabled' 提示。"""
    # 触发 slash_mcp 模块加载(注册 @_register)
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    repl = _fake_repl(manager=None)
    result = await _COMMANDS["mcp"](repl, [])
    assert result is False
    out = repl.console.file.getvalue()
    assert "disabled" in out.lower() or "no-mcp" in out.lower()


async def test_slash_mcp_prints_server_table():
    """/mcp 列每个 server 一行:name + status + tool_count。"""
    from agent_lg.mcp.types import (
        McpServerStatus, ServerStateSnapshot, TransportKind,
    )
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.list_servers.return_value = [
        ServerStateSnapshot(
            name="fs", kind=TransportKind.stdio,
            status=McpServerStatus.connected, tool_count=14,
            error=None, started_at=datetime.now(tz=timezone.utc),
        ),
        ServerStateSnapshot(
            name="gh", kind=TransportKind.http,
            status=McpServerStatus.failed, tool_count=0,
            error="dns fail", started_at=None,
        ),
    ]
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, [])
    out = repl.console.file.getvalue()
    assert "fs" in out
    assert "gh" in out
    assert "14" in out
    assert "dns fail" in out or "failed" in out.lower()


async def test_slash_mcp_reload_all():
    """/mcp reload → manager.reload(None)。"""
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.reload = AsyncMock()
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, ["reload"])
    manager.reload.assert_awaited_once_with(None)


async def test_slash_mcp_reload_single():
    """/mcp reload github → manager.reload('github')。"""
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.reload = AsyncMock()
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, ["reload", "github"])
    manager.reload.assert_awaited_once_with("github")


async def test_slash_mcp_enable():
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.enable = AsyncMock()
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, ["enable", "github"])
    manager.enable.assert_awaited_once_with("github")


async def test_slash_mcp_disable():
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.disable = AsyncMock()
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, ["disable", "github"])
    manager.disable.assert_awaited_once_with("github")


async def test_slash_mcp_logs():
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.tail_logs.return_value = "line1\nline2\nline3\n"
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, ["logs", "github"])
    out = repl.console.file.getvalue()
    assert "line2" in out


async def test_slash_mcp_enable_requires_name():
    """/mcp enable(不带 name)→ 打 usage 提示,不调 manager."""
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    manager.enable = AsyncMock()
    repl = _fake_repl(manager=manager)
    await _COMMANDS["mcp"](repl, ["enable"])
    manager.enable.assert_not_awaited()
    out = repl.console.file.getvalue()
    assert "usage" in out.lower() or "缺" in out or "需要" in out


async def test_slash_mcp_unknown_subcommand():
    """/mcp foobar → 打 help / usage,不抛。"""
    import agent_lg.cli.slash_mcp  # noqa: F401
    from agent_lg.cli.slash import _COMMANDS

    manager = MagicMock()
    repl = _fake_repl(manager=manager)
    result = await _COMMANDS["mcp"](repl, ["foobar"])
    assert result is False  # REPL 不退出
