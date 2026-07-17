"""assemble_tools 分组 wrap timeout 语义。"""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.tools import StructuredTool


def _fake_settings():
    """绕过 LLM_API_KEY 必填。"""
    os.environ.setdefault("LLM_API_KEY", "test")
    from agent_lg.config.settings import Settings
    return Settings()  # type: ignore[call-arg]


def _mk_tool(name: str) -> StructuredTool:
    async def _r(**kw): return "ok"
    return StructuredTool.from_function(
        coroutine=_r, name=name, description="fake",
        args_schema={"type": "object", "properties": {}},
    )


def _fake_blob_store(tmp_path: Path):
    from agent_lg.media.blob import FileBlobStore
    return FileBlobStore(tmp_path / "blobs")


async def test_assemble_tools_without_mcp_manager_matches_baseline(tmp_path) -> None:
    """mcp_manager=None → 行为等同 Plan A 的 assemble_tools。"""
    from agent_lg.tools.assembly import assemble_tools

    tools, registry, _skill_registry = await assemble_tools(
        _fake_settings(), _fake_blob_store(tmp_path), mcp_manager=None
    )
    # 至少内置工具都在
    names = {t.name for t in tools}
    assert "read_file" in names
    assert "write_file" in names
    # 没有 mcp__ 前缀的
    assert not any(n.startswith("mcp__") for n in names)


async def test_assemble_tools_with_mcp_manager_appends_mcp_tools(tmp_path) -> None:
    """mcp_manager 有 tool → 追加到 tools 列表尾部。"""
    from agent_lg.tools.assembly import assemble_tools

    fake_manager = MagicMock()
    fake_manager.list_tools.return_value = [_mk_tool("mcp__fs__read_file")]

    fake_client = MagicMock()
    fake_client.config.timeout = None
    fake_manager.servers.return_value = {"fs": fake_client}

    tools, _reg, _skill_reg = await assemble_tools(
        _fake_settings(), _fake_blob_store(tmp_path), mcp_manager=fake_manager
    )
    names = {t.name for t in tools}
    assert "mcp__fs__read_file" in names
    assert "read_file" in names  # 内置也在


async def test_assemble_tools_mcp_uses_per_server_timeout(tmp_path) -> None:
    """MCP tool 的 wrap timeout 应用 per-server config.timeout;
    内置 tool 走 settings.tool_timeout_default_sec。

    验证方式:mock wrap_tool 记录每次调用的 timeout 参数。
    """
    from agent_lg.tools import assembly as assembly_module

    fake_manager = MagicMock()
    fake_manager.list_tools.return_value = [_mk_tool("mcp__fs__read_file")]
    fake_client = MagicMock()
    fake_client.config.timeout = 120  # per-server override
    fake_manager.servers.return_value = {"fs": fake_client}

    wrap_calls: list[dict] = []

    def _spy_wrap_tool(t, *, timeout):
        wrap_calls.append({"name": t.name, "timeout": timeout})
        return t

    def _spy_wrap_tools(lst, *, timeout):
        return [_spy_wrap_tool(t, timeout=timeout) for t in lst]

    # monkeypatch wrap_tool + wrap_tools
    original_wrap_tools = assembly_module.wrap_tools
    monkeypatch_target = getattr(assembly_module, "wrap_tool", None)
    assembly_module.wrap_tools = _spy_wrap_tools
    if monkeypatch_target is not None:
        assembly_module.wrap_tool = _spy_wrap_tool
    else:
        # 若 assembly 只 import wrap_tools 没 import wrap_tool,implementer
        # 需要加 import
        pass

    settings = _fake_settings()
    try:
        tools, _, _skill_reg = await assembly_module.assemble_tools(
            settings, _fake_blob_store(tmp_path), mcp_manager=fake_manager,
        )
    finally:
        assembly_module.wrap_tools = original_wrap_tools
        if monkeypatch_target is not None:
            assembly_module.wrap_tool = monkeypatch_target

    # 内置 tool 走 settings.tool_timeout_default_sec
    builtin_calls = [c for c in wrap_calls if not c["name"].startswith("mcp__")]
    assert builtin_calls, "至少应该有内置 tool 被 wrap"
    for c in builtin_calls:
        assert c["timeout"] == settings.tool_timeout_default_sec

    # MCP tool 走 per-server timeout(120)
    mcp_calls = [c for c in wrap_calls if c["name"].startswith("mcp__")]
    assert len(mcp_calls) == 1
    assert mcp_calls[0]["timeout"] == 120.0


async def test_assemble_tools_mcp_no_per_server_uses_default(tmp_path) -> None:
    """server.config.timeout=None → 用 settings.mcp_timeout_default_sec 而非
    settings.tool_timeout_default_sec。这两个默认值可能不同。"""
    from agent_lg.tools import assembly as assembly_module

    fake_manager = MagicMock()
    fake_manager.list_tools.return_value = [_mk_tool("mcp__fs__read")]
    fake_client = MagicMock()
    fake_client.config.timeout = None
    fake_manager.servers.return_value = {"fs": fake_client}

    wrap_calls: list[dict] = []

    def _spy_wrap_tool(t, *, timeout):
        wrap_calls.append({"name": t.name, "timeout": timeout})
        return t

    def _spy_wrap_tools(lst, *, timeout):
        return [_spy_wrap_tool(t, timeout=timeout) for t in lst]

    original_wrap = assembly_module.wrap_tools
    assembly_module.wrap_tools = _spy_wrap_tools
    if hasattr(assembly_module, "wrap_tool"):
        original_wrap_single = assembly_module.wrap_tool
        assembly_module.wrap_tool = _spy_wrap_tool
    else:
        original_wrap_single = None

    settings = _fake_settings()
    try:
        await assembly_module.assemble_tools(settings, _fake_blob_store(tmp_path), mcp_manager=fake_manager)
    finally:
        assembly_module.wrap_tools = original_wrap
        if original_wrap_single is not None:
            assembly_module.wrap_tool = original_wrap_single

    mcp_calls = [c for c in wrap_calls if c["name"].startswith("mcp__")]
    assert len(mcp_calls) == 1
    # 应该是 mcp_timeout_default_sec,而不是 tool_timeout_default_sec
    assert mcp_calls[0]["timeout"] == float(settings.mcp_timeout_default_sec)
