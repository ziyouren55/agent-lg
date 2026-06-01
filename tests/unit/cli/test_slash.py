"""斜杠命令注册表 + dispatch 行为。

为了不依赖真 Repl，测试用一个轻量 _StubRepl 暴露 slash 需要的最小接口：
- console（捕输出）
- thread_id（被 /clear 重置）
- renderer / renderer_factory（被 /clear 换）
"""

from __future__ import annotations

import asyncio
from io import StringIO

from rich.console import Console

from agent_lg.cli.slash import dispatch


class _DummyRenderer:
    pass


class _DebugRenderer:
    """用于 /debug 命令测试的 stub renderer。"""

    def __init__(self) -> None:
        self.debug = False


class _StubRepl:
    def __init__(self) -> None:
        self.out = StringIO()
        self.console = Console(file=self.out, force_terminal=False, no_color=True)
        self.thread_id = "old-thread"
        self.renderer = _DummyRenderer()
        self.renderer_factory = lambda: _DummyRenderer()


def test_dispatch_exit_returns_true() -> None:
    repl = _StubRepl()
    assert asyncio.run(dispatch("/exit", repl)) is True


def test_dispatch_clear_resets_thread_and_renderer() -> None:
    repl = _StubRepl()
    old_thread = repl.thread_id
    old_renderer = repl.renderer
    result = asyncio.run(dispatch("/clear", repl))
    assert result is False
    assert repl.thread_id != old_thread
    assert repl.renderer is not old_renderer


def test_dispatch_help_prints_command_list() -> None:
    repl = _StubRepl()
    result = asyncio.run(dispatch("/help", repl))
    assert result is False
    output = repl.out.getvalue()
    for name in ("exit", "clear", "help"):
        assert name in output


def test_dispatch_unknown_prints_error() -> None:
    repl = _StubRepl()
    result = asyncio.run(dispatch("/foo", repl))
    assert result is False
    assert "未知命令" in repl.out.getvalue()


def test_dispatch_slash_with_only_whitespace_does_not_crash() -> None:
    """`/   ` 不应让 REPL 崩——应该走未知命令分支。"""
    repl = _StubRepl()
    result = asyncio.run(dispatch("/   ", repl))
    assert result is False
    assert "未知命令" in repl.out.getvalue()


def test_dispatch_passes_args_to_command() -> None:
    """新签名：cmd(repl, args) —— args 是 / 后第二个 token 起的 list。"""
    from agent_lg.cli import slash

    captured: list[list[str]] = []

    @slash._register("_test_args", "测试用：捕获 args")
    async def _cmd(repl, args: list[str]) -> bool:
        captured.append(args)
        return False

    try:
        repl = _StubRepl()
        asyncio.run(slash.dispatch("/_test_args foo bar baz", repl))
        assert captured == [["foo", "bar", "baz"]]

        asyncio.run(slash.dispatch("/_test_args", repl))
        assert captured[-1] == []
    finally:
        slash._COMMANDS.pop("_test_args", None)
        slash._HELP_TEXT.pop("_test_args", None)


def test_dispatch_debug_on_sets_renderer_debug_true() -> None:
    repl = _StubRepl()
    repl.renderer = _DebugRenderer()
    repl.renderer.debug = False
    asyncio.run(dispatch("/debug on", repl))
    assert repl.renderer.debug is True


def test_dispatch_debug_off_sets_renderer_debug_false() -> None:
    repl = _StubRepl()
    repl.renderer = _DebugRenderer()
    repl.renderer.debug = True
    asyncio.run(dispatch("/debug off", repl))
    assert repl.renderer.debug is False


def test_dispatch_debug_no_arg_toggles() -> None:
    repl = _StubRepl()
    repl.renderer = _DebugRenderer()
    repl.renderer.debug = False
    asyncio.run(dispatch("/debug", repl))
    assert repl.renderer.debug is True
    asyncio.run(dispatch("/debug", repl))
    assert repl.renderer.debug is False


def test_dispatch_debug_invalid_arg_keeps_state_and_warns() -> None:
    repl = _StubRepl()
    repl.renderer = _DebugRenderer()
    repl.renderer.debug = False
    asyncio.run(dispatch("/debug bogus", repl))
    assert repl.renderer.debug is False  # 不变
    assert "无效" in repl.out.getvalue() or "invalid" in repl.out.getvalue().lower()


def test_dispatch_debug_renderer_without_debug_attr_does_not_crash() -> None:
    """非 PanelRenderer（hypothetical Web renderer 未来无 debug 字段）也不该挂。"""
    repl = _StubRepl()
    # _DummyRenderer 没有 debug 属性
    asyncio.run(dispatch("/debug on", repl))  # 不应抛


async def test_slash_compact_calls_repl_run_compact_now() -> None:
    """`/compact` 应该调用 repl._run_compact_now() 而不是发消息走图。"""
    from agent_lg.cli.slash import dispatch

    called: list[str] = []

    class FakeRepl:
        async def _run_compact_now(self) -> None:
            called.append("ran")

    repl = FakeRepl()
    handled = await dispatch("/compact", repl)  # type: ignore[arg-type]
    assert handled is True
    assert called == ["ran"]


async def test_slash_compact_unknown_returns_false() -> None:
    """非 /compact 命令不被这个 handler 拦。"""
    from io import StringIO

    from agent_lg.cli.slash import dispatch

    class FakeRepl:
        def __init__(self) -> None:
            self.console = Console(file=StringIO(), force_terminal=False, no_color=True)

        async def _run_compact_now(self) -> None:
            raise AssertionError("不该被调用")

    handled = await dispatch("/nope", FakeRepl())  # type: ignore[arg-type]
    assert handled is False
