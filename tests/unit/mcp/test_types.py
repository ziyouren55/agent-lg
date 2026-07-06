"""mcp/types.py: 枚举 + 快照数据类 + McpError 边界的静态属性。"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import datetime

import pytest

from agent_lg.errors.types import AgentError, McpError
from agent_lg.mcp.types import (
    McpServerStatus,
    ServerStateSnapshot,
    TransportKind,
)


def test_mcp_server_status_members() -> None:
    assert McpServerStatus.connecting.value == "connecting"
    assert McpServerStatus.connected.value == "connected"
    assert McpServerStatus.disabled.value == "disabled"
    assert McpServerStatus.failed.value == "failed"


def test_transport_kind_members() -> None:
    assert TransportKind.stdio.value == "stdio"
    assert TransportKind.http.value == "http"
    assert TransportKind.sse.value == "sse"


def test_snapshot_is_frozen() -> None:
    snap = ServerStateSnapshot(
        name="fs",
        kind=TransportKind.stdio,
        status=McpServerStatus.connected,
        tool_count=3,
        error=None,
        started_at=datetime(2026, 7, 6, 12, 0, 0),
    )
    with pytest.raises(FrozenInstanceError):
        snap.name = "other"  # type: ignore[misc]
    assert snap.tool_count == 3


def test_snapshot_error_and_started_at_nullable() -> None:
    snap = ServerStateSnapshot(
        name="x",
        kind=TransportKind.http,
        status=McpServerStatus.failed,
        tool_count=0,
        error="boom",
        started_at=None,
    )
    assert snap.error == "boom"
    assert snap.started_at is None


def test_mcp_error_is_agent_error() -> None:
    exc = McpError("boom")
    assert isinstance(exc, AgentError)
    assert str(exc) == "boom"
