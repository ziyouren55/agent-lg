"""/recursion slash 命令行为测试。"""

from __future__ import annotations

from io import StringIO
from typing import Any
from uuid import uuid4

import pytest
from rich.console import Console

from agent_lg.cli.slash import dispatch
from agent_lg.runtime.recursion import RuntimeRecursionConfig


class _StubRepl:
    """最小化 Repl 替身,只满足 slash 命令需要的属性。"""

    def __init__(self) -> None:
        self.console = Console(file=StringIO(), width=80, force_terminal=False)
        self.thread_id = uuid4().hex
        self.renderer_factory = lambda: object()
        self.renderer = self.renderer_factory()
        self.recursion_config = RuntimeRecursionConfig(
            soft_limit=50, extension_grants=3, extension_size=50, hard_ceiling=500
        )


async def test_recursion_show_default() -> None:
    repl = _StubRepl()
    await dispatch("/recursion show", repl)  # type: ignore[arg-type]
    output = repl.console.file.getvalue()
    assert "soft_limit" in output
    assert "50" in output
    assert "extension_grants" in output
    assert "hard_ceiling" in output


async def test_recursion_no_args_equals_show() -> None:
    repl = _StubRepl()
    await dispatch("/recursion", repl)  # type: ignore[arg-type]
    output = repl.console.file.getvalue()
    assert "soft_limit" in output


async def test_recursion_set_valid_field() -> None:
    repl = _StubRepl()
    await dispatch("/recursion set soft_limit 80", repl)  # type: ignore[arg-type]
    assert repl.recursion_config.soft_limit == 80


async def test_recursion_set_unknown_field_warns() -> None:
    repl = _StubRepl()
    await dispatch("/recursion set bogus 10", repl)  # type: ignore[arg-type]
    output = repl.console.file.getvalue()
    assert "未知字段" in output or "unknown" in output.lower()
    # 配置未变
    assert repl.recursion_config.soft_limit == 50


async def test_recursion_set_invalid_value_keeps_old_config() -> None:
    """ConfigError(如 hard_ceiling < soft_limit)不能改坏 repl.recursion_config。"""
    repl = _StubRepl()
    original_ceiling = repl.recursion_config.hard_ceiling
    await dispatch("/recursion set hard_ceiling 10", repl)  # type: ignore[arg-type]
    output = repl.console.file.getvalue()
    assert "ConfigError" in output or "hard_ceiling" in output
    # 配置未变
    assert repl.recursion_config.hard_ceiling == original_ceiling


async def test_recursion_set_non_int_warns() -> None:
    repl = _StubRepl()
    await dispatch("/recursion set soft_limit abc", repl)  # type: ignore[arg-type]
    output = repl.console.file.getvalue()
    assert "整数" in output or "int" in output.lower()
    assert repl.recursion_config.soft_limit == 50


async def test_recursion_preset_known() -> None:
    repl = _StubRepl()
    await dispatch("/recursion preset tight", repl)  # type: ignore[arg-type]
    assert repl.recursion_config.soft_limit == 30
    assert repl.recursion_config.extension_grants == 1
    assert repl.recursion_config.hard_ceiling == 100


async def test_recursion_preset_off_disables_extension() -> None:
    repl = _StubRepl()
    await dispatch("/recursion preset off", repl)  # type: ignore[arg-type]
    assert repl.recursion_config.extension_grants == 0


async def test_recursion_preset_unknown_warns() -> None:
    repl = _StubRepl()
    original = repl.recursion_config.soft_limit
    await dispatch("/recursion preset bogus", repl)  # type: ignore[arg-type]
    output = repl.console.file.getvalue()
    assert "未知 preset" in output or "available" in output.lower() or "preset" in output.lower()
    # 配置未变
    assert repl.recursion_config.soft_limit == original


async def test_recursion_preset_resets_grants_used() -> None:
    repl = _StubRepl()
    repl.recursion_config.grants_used = 5
    await dispatch("/recursion preset default", repl)  # type: ignore[arg-type]
    assert repl.recursion_config.grants_used == 0


async def test_clear_does_not_reset_recursion_config() -> None:
    """spec §4.1 关键不变量: /clear 不影响 recursion_config(REPL 进程态)。"""
    repl = _StubRepl()
    repl.recursion_config.soft_limit = 80
    repl.recursion_config.extension_grants = 5
    await dispatch("/clear", repl)  # type: ignore[arg-type]
    assert repl.recursion_config.soft_limit == 80
    assert repl.recursion_config.extension_grants == 5
