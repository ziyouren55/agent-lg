"""MCP 子系统的公共类型与快照数据类。

- McpServerStatus / TransportKind: 状态与 transport 类型枚举
- ServerStateSnapshot: 给 CLI /mcp list 展示用的只读快照(Plan B 才会消费)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class McpServerStatus(str, Enum):
    """MCP server 的生命周期状态。字符串枚举便于 JSON 序列化和日志。"""

    connecting = "connecting"    # 启动阶段
    connected = "connected"      # 正常运行
    disabled = "disabled"        # 用户运行时手动禁用(不影响配置)
    failed = "failed"            # 重连也救不回来


class TransportKind(str, Enum):
    """MCP transport 类型。与 config.py 的 discriminator 字段值对齐。"""

    stdio = "stdio"
    http = "http"                # StreamableHTTP
    sse = "sse"


@dataclass(frozen=True)
class ServerStateSnapshot:
    """给 /mcp list 展示用的只读快照。

    frozen=True 保证外部拿到后不能修改;每次 McpClient.status_snapshot()
    生成一个新实例。
    """

    name: str
    kind: TransportKind
    status: McpServerStatus
    tool_count: int
    error: str | None           # failed 时的原因,其他状态为 None
    started_at: datetime | None  # connected 之后有值,用于计算 uptime
