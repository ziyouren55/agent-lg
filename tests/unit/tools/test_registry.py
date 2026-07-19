"""ToolRegistry / ToolSource / BuiltinSource 单测。"""

from __future__ import annotations

import logging

import pytest
from langchain_core.tools import BaseTool

from agent_lg.tools import BUILTIN_TOOLS
from agent_lg.tools.registry import BuiltinSource, ToolRegistry


class TestBuiltinSource:
    @pytest.mark.asyncio
    async def test_load_returns_builtin_tools(self) -> None:
        src = BuiltinSource()
        tools = await src.load()
        assert tools == list(BUILTIN_TOOLS)
        assert all(isinstance(t, BaseTool) for t in tools)

    def test_name_is_builtin(self) -> None:
        assert BuiltinSource().name == "builtin"


class TestToolRegistry:
    @pytest.mark.asyncio
    async def test_register_one_source_returns_its_tools(self) -> None:
        src = BuiltinSource()
        reg = ToolRegistry()
        reg.register(src)
        tools = await reg.list_tools()
        assert tools == list(BUILTIN_TOOLS)

    @pytest.mark.asyncio
    async def test_empty_registry_returns_empty_list(self) -> None:
        reg = ToolRegistry()
        assert await reg.list_tools() == []


class _FailingSource:
    name = "failing"

    async def load(self) -> list[BaseTool]:
        raise RuntimeError("boom")


class TestRegistryFailureTolerance:
    @pytest.mark.asyncio
    async def test_failing_source_is_skipped_others_proceed(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        reg = ToolRegistry()
        reg.register(_FailingSource())
        reg.register(BuiltinSource())
        with caplog.at_level(logging.WARNING):
            tools = await reg.list_tools()
        # builtin 工具仍然返回
        assert tools == list(BUILTIN_TOOLS)
        # warning 日志包含 source 名 + 异常文本
        assert any(
            "failing" in rec.message and "boom" in rec.message
            for rec in caplog.records
        )


class TestRegistryLen:
    def test_len_reflects_source_count(self) -> None:
        reg = ToolRegistry()
        assert len(reg) == 0
        reg.register(BuiltinSource())
        assert len(reg) == 1


def test_builtin_tools_includes_new_tools() -> None:
    from agent_lg.tools import BUILTIN_TOOLS

    names = {t.name for t in BUILTIN_TOOLS}
    assert {"edit_file", "multi_edit", "grep_search", "ls"} <= names
