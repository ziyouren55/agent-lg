"""web lifespan 装配 MCP 端到端 —— 守护"web 装了 MCP"契约 + lifespan 干净起停。

对齐 test_subagent_assembled.py 模式(缺口②的防线),扩到 MCP。
真 MCP 用 npx filesystem server;无 npx 时降级只验"mcp_enabled=False 路径不炸"。
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Sequence

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

from agent_lg.web.app import create_app


class _FakeLLM(FakeMessagesListChatModel):
    def bind_tools(self, tools: Sequence[Any], **_kw: Any) -> "_FakeLLM":  # noqa: ARG002
        return self


def _settings(tmp_path):
    """构造测试用 Settings（与其他 web 集成测保持一致，用真 Settings 类）。

    显式禁用 MCP（Settings 默认 mcp_enabled=True，测试需关掉以免连真实服务）。
    """
    from agent_lg.config.settings import Settings
    return Settings(
        _env_file=None, LLM_API_KEY="k", LLM_BASE_URL="http://t",
        LLM_MODEL_ID="m", LLM_API_PROVIDER="litellm", LLM_MODEL_PROVIDER="openai",
        AGENT_LG_ARCHIVE_ENABLED=True, AGENT_LG_ARCHIVE_DIR=str(tmp_path / "archive"),
        MCP_ENABLED=False,  # 关掉 MCP，避免测试尝试连真实 MCP server
    )


def test_mcp_disabled_lifespan_starts_clean(tmp_path, monkeypatch) -> None:
    """mcp_enabled=False:lifespan 起停不炸,graph 只有内置 + subagent 工具。"""
    fake = _FakeLLM(responses=[])
    monkeypatch.setattr("agent_lg.web.app.create_chat_model", lambda: fake)

    s = _settings(tmp_path)
    assert s.mcp_enabled is False  # 确认 MCP 已禁用

    app = create_app(settings=s, mount_static=False)
    with TestClient(app):  # 触发 lifespan startup + shutdown
        # startup 后 app.state.web 才存在
        assert app.state.web is not None
        assert hasattr(app.state.web, "tool_names")
    # 退出 with → lifespan shutdown 无异常


@pytest.mark.skipif(shutil.which("npx") is None, reason="npx not available")
def test_mcp_enabled_lifespan_wires_mcp_tools(tmp_path, monkeypatch) -> None:
    """mcp_enabled=True + 真 filesystem server:graph 工具表含 mcp__fs__ 工具。"""
    from agent_lg.config.settings import Settings

    base = (Path.cwd() / ".pytest-mcp-e2e").resolve()
    base.mkdir(exist_ok=True)
    ws = Path(tempfile.mkdtemp(prefix="web-", dir=str(base))).resolve()

    from agent_lg.mcp.config import StdioServerConfig

    def _fake_load(_path):
        return {"fs": StdioServerConfig(
            command="npx",
            args=["-y", "@modelcontextprotocol/server-filesystem", str(ws)],
            env={}, enabled=True, timeout=None,
        )}

    # McpManager 内部用的那个引用点（brief 指定 monkeypatch 路径）
    from agent_lg.mcp import manager as mcp_manager_mod
    monkeypatch.setattr(mcp_manager_mod, "load_mcp_config", _fake_load)

    fake = _FakeLLM(responses=[])
    monkeypatch.setattr("agent_lg.web.app.create_chat_model", lambda: fake)

    # mcp_enabled=True 的 Settings
    s = Settings(
        _env_file=None, LLM_API_KEY="k", LLM_BASE_URL="http://t",
        LLM_MODEL_ID="m", LLM_API_PROVIDER="litellm", LLM_MODEL_PROVIDER="openai",
        AGENT_LG_ARCHIVE_ENABLED=True, AGENT_LG_ARCHIVE_DIR=str(tmp_path / "archive"),
        MCP_ENABLED=True,
    )

    app = create_app(settings=s, mount_static=False)
    try:
        with TestClient(app):
            names = list(getattr(app.state.web, "tool_names", []))
            assert any(n.startswith("mcp__fs__") for n in names), (
                f"graph 应含 mcp__fs__ 工具，实际 {names}"
            )
    finally:
        shutil.rmtree(ws, ignore_errors=True)
