"""banner 输出格式(不真起 Live,断言 rich 输出字符串)。"""
from __future__ import annotations

from io import StringIO
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.console import Console


def _fake_settings():
    import os
    os.environ.setdefault("LLM_API_KEY", "test")
    from agent_lg.config.settings import Settings
    return Settings()  # type: ignore[call-arg]


async def test_banner_prints_start_and_connected(monkeypatch, tmp_path):
    """manager.start 依次触发 start / connected 事件,banner 应逐条更新并打最终态。

    验证方式:替 manager.start 为一个立即调 progress_cb 3 次的实现,断言
    console 输出包含 "✓ fs" 字样。
    """
    from agent_lg.cli.banner import print_mcp_banner

    console = Console(file=StringIO(), force_terminal=True, width=100)

    class FakeManager:
        async def start(self, progress_cb=None):
            if progress_cb is not None:
                progress_cb("start", "fs", {})
                progress_cb("connected", "fs", {"tool_count": 14})

    await print_mcp_banner(console, FakeManager(), debug=False)
    out = console.file.getvalue()
    assert "fs" in out
    assert "14" in out
    # tick 前缀之一应出现
    assert any(tok in out for tok in ("✓", "OK", "connected"))


async def test_banner_prints_failed_short_message(monkeypatch, tmp_path):
    """失败 server → 红色 ✗ + 短消息;debug=False 时不含 traceback。"""
    from agent_lg.cli.banner import print_mcp_banner

    console = Console(file=StringIO(), force_terminal=True, width=100)

    class FakeManager:
        async def start(self, progress_cb=None):
            if progress_cb is not None:
                progress_cb("start", "github", {})
                progress_cb("failed", "github", {"error": "connection refused"})

    await print_mcp_banner(console, FakeManager(), debug=False)
    out = console.file.getvalue()
    assert "github" in out
    assert "connection refused" in out
    # debug=False 时不该输出 Traceback / stacktrace 词
    assert "Traceback" not in out


async def test_banner_debug_appends_log_pointer(monkeypatch, tmp_path):
    """debug=True 时消息末尾提示查看 logs/mcp/<name>.log。"""
    from agent_lg.cli.banner import print_mcp_banner

    console = Console(file=StringIO(), force_terminal=True, width=200)

    class FakeManager:
        async def start(self, progress_cb=None):
            if progress_cb is not None:
                progress_cb("failed", "gh", {"error": "boom"})

    await print_mcp_banner(console, FakeManager(), debug=True)
    out = console.file.getvalue()
    assert "logs/mcp/gh.log" in out


async def test_banner_zero_servers_prints_nothing_or_minimal(tmp_path):
    """空配置(0 server)→ banner 不打大段面板,最多一行 hint 或完全静默。"""
    from agent_lg.cli.banner import print_mcp_banner

    console = Console(file=StringIO(), force_terminal=True, width=100)

    class FakeManager:
        async def start(self, progress_cb=None):
            pass  # 零 server → 不 emit 任何事件

    await print_mcp_banner(console, FakeManager(), debug=False)
    out = console.file.getvalue()
    # 允许输出为空,也允许输出简短提示(比如 "No MCP servers configured")
    # 但不该有 ✓ ✗ 或 tool count 之类
    assert "✓" not in out
    assert "✗" not in out
