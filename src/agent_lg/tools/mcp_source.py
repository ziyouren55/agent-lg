"""MCP 工具来源。ToolSource 契约的第三个实现(除 BuiltinSource / RagSource)。

设计准则(与 Plan A 的"依赖方向"契约对齐):
- 仅从 agent_lg.mcp 顶层 import(不戳 agent_lg.mcp.manager / client 内部)
- 双职责:
    load()                        —— ToolSource Protocol 契约
    get_tool_timeout(name, default) —— assemble_tools 层查 per-server timeout 用

为什么不把 timeout 直接挂在 tool 对象上(比如 BaseTool.metadata):这样耦合更浅
—— tool 对象保持原生,只在 assemble_tools 里由这个 source 提供 timeout 查询。
"""
from __future__ import annotations

import logging

from langchain_core.tools import BaseTool

try:
    from agent_lg.mcp import McpManager
except ImportError:
    # Fallback: McpManager not yet in __all__, load from submodule
    from agent_lg.mcp.manager import McpManager  # type: ignore[attr-defined]

_logger = logging.getLogger(__name__)


class McpSource:
    """ToolSource 契约实现。manager=None 时是完全 no-op(--no-mcp 逃生舱场景)。"""

    name = "mcp"

    def __init__(self, manager: McpManager | None) -> None:
        self._manager = manager

    async def load(self) -> list[BaseTool]:
        """返回 manager 里所有 connected server 的 tool 聚合。None → []。"""
        if self._manager is None:
            return []
        return self._manager.list_tools()

    def get_tool_timeout(
        self, tool_name: str, default: float
    ) -> float:
        """查 tool 所属 server 的 timeout。

        - manager=None → default
        - tool_name 不以 `mcp__` 开头 → default(防御)
        - server 不在 manager.servers() → default(比如 tool 是旧快照,server 已 disable)
        - server.config.timeout=None → default
        - server.config.timeout=<int> → float(timeout)
        """
        if self._manager is None:
            return default
        if not tool_name.startswith("mcp__"):
            return default
        # tool_name = "mcp__<server>__<original>",按第 2 个 "__" 切
        # 注意:server_name 里 Plan A config 加载已过滤含 "__" 的,所以下面
        # split 后前两段是 ["mcp", server_name],第 3 段起是 original tool
        parts = tool_name.split("__", 2)
        if len(parts) < 3:
            return default
        server_name = parts[1]
        client = self._manager.servers().get(server_name)
        if client is None:
            return default
        per_server = client.config.timeout
        if per_server is None:
            return default
        return float(per_server)
