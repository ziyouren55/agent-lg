"""run_shell 工具的边界测试。

约定：用 monkeypatch.chdir(tmp_path) 隔离 cwd；用 monkeypatch.setattr 改
sys.platform 测 Windows 拒绝路径。
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys

import pytest

from agent_lg.errors import ToolError
from agent_lg.tools.shell import _MAX_BYTES, _TIMEOUT_MAX, _TIMEOUT_MIN, run_shell


async def test_run_shell_rejects_empty_command(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ToolError) as exc:
        await run_shell.ainvoke({"command": ""})
    assert "不能为空" in str(exc.value)


async def test_run_shell_rejects_whitespace_only_command(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ToolError):
        await run_shell.ainvoke({"command": "   \t\n  "})


async def test_run_shell_rejects_timeout_below_min(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ToolError) as exc:
        await run_shell.ainvoke({"command": "true", "timeout_seconds": 0})
    assert "timeout_seconds" in str(exc.value)


async def test_run_shell_rejects_timeout_above_max(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ToolError):
        await run_shell.ainvoke({"command": "true", "timeout_seconds": _TIMEOUT_MAX + 1})


async def test_run_shell_raises_on_windows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("agent_lg.tools.shell.sys.platform", "win32")
    with pytest.raises(ToolError) as exc:
        await run_shell.ainvoke({"command": "true"})
    assert "Unix" in str(exc.value)
