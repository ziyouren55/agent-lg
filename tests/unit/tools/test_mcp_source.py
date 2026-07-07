"""McpSource: ToolSource 契约 + per-server timeout 查询。"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from langchain_core.tools import StructuredTool

from agent_lg.tools.mcp_source import McpSource


def _mk_tool(name: str) -> StructuredTool:
    async def _r(**kw): return "ok"
    return StructuredTool.from_function(
        coroutine=_r, name=name, description="fake",
        args_schema={"type": "object", "properties": {}},
    )


async def test_mcp_source_no_manager_returns_empty() -> None:
    """--no-mcp 场景:manager=None → load 返空。"""
    src = McpSource(manager=None)
    assert src.name == "mcp"
    assert await src.load() == []


async def test_mcp_source_with_manager_returns_tools() -> None:
    """有 manager → load 返 manager.list_tools()。"""
    manager = MagicMock()
    tools = [_mk_tool("mcp__fs__read"), _mk_tool("mcp__gh__issue")]
    manager.list_tools.return_value = tools

    src = McpSource(manager=manager)
    result = await src.load()
    assert result == tools


def test_get_tool_timeout_uses_per_server_override() -> None:
    """server config.timeout=120 → tool 拿 120。"""
    manager = MagicMock()
    fake_client = MagicMock()
    fake_client.config.timeout = 120
    manager.servers.return_value = {"fs": fake_client}

    src = McpSource(manager=manager)
    assert src.get_tool_timeout("mcp__fs__read_file", default=60) == 120.0


def test_get_tool_timeout_falls_back_to_default() -> None:
    """server config.timeout=None → tool 拿 default。"""
    manager = MagicMock()
    fake_client = MagicMock()
    fake_client.config.timeout = None
    manager.servers.return_value = {"fs": fake_client}

    src = McpSource(manager=manager)
    assert src.get_tool_timeout("mcp__fs__read_file", default=60) == 60.0


def test_get_tool_timeout_unknown_server_returns_default() -> None:
    """tool_name 里的 server 不在 manager.servers() → default。"""
    manager = MagicMock()
    manager.servers.return_value = {}

    src = McpSource(manager=manager)
    assert src.get_tool_timeout("mcp__ghost__t", default=60) == 60.0


def test_get_tool_timeout_non_mcp_name_returns_default() -> None:
    """tool_name 不以 mcp__ 开头 → 直接返 default(防御性)。"""
    manager = MagicMock()
    src = McpSource(manager=manager)
    assert src.get_tool_timeout("read_file", default=60) == 60.0
    assert src.get_tool_timeout("mcp__missing_only_one_underscore", default=60) == 60.0


def test_get_tool_timeout_when_manager_none() -> None:
    """manager=None → 直接返 default。"""
    src = McpSource(manager=None)
    assert src.get_tool_timeout("mcp__fs__read_file", default=60) == 60.0
