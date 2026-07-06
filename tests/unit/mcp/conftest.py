"""mcp 测试共享 fixture。

- make_mcp_tool: 造一个 mcp.types.Tool 实例,填最小字段
"""
from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def make_mcp_tool():
    """工厂 fixture: 生成一个 mcp.types.Tool 实例。

    用法:
        tool = make_mcp_tool(name="read_file", inputSchema={"type":"object", ...})
    """
    from mcp.types import Tool

    def _make(
        name: str = "echo",
        description: str = "echo tool",
        inputSchema: dict[str, Any] | None = None,
    ):
        if inputSchema is None:
            inputSchema = {
                "type": "object",
                "properties": {"msg": {"type": "string"}},
                "required": ["msg"],
            }
        return Tool(
            name=name,
            description=description,
            inputSchema=inputSchema,
        )

    return _make
