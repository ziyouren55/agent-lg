"""agent-lg MCP (Model Context Protocol) 集成子系统。

Plan A 交付: 配置加载、SDK 适配、transport 工厂、生命周期、日志、断线重连、
McpClient 单 server 完整生命周期。

Plan B 追加: McpManager 聚合多 client + 生命周期编排; tools/mcp_source.py
McpSource(不在此 __init__ 暴露 —— 它是 tools 层的实现细节)。

依赖方向规则: 除 tools/mcp_source.py 和 cli/slash_mcp.py 外, 禁止其他模块
import agent_lg.mcp 的内部子模块; 所有外部消费只能从 agent_lg.mcp 顶层
拿 __all__ 列出的符号。
"""
from __future__ import annotations

from agent_lg.mcp.client import McpClient
from agent_lg.mcp.config import (
    HttpServerConfig,
    McpServerConfig,
    SseServerConfig,
    StdioServerConfig,
    load_mcp_config,
)
from agent_lg.mcp.manager import McpManager
from agent_lg.mcp.types import (
    McpServerStatus,
    ServerStateSnapshot,
    TransportKind,
)

__all__ = [
    "McpClient",
    "McpManager",
    "McpServerConfig",
    "StdioServerConfig",
    "HttpServerConfig",
    "SseServerConfig",
    "load_mcp_config",
    "McpServerStatus",
    "TransportKind",
    "ServerStateSnapshot",
]
