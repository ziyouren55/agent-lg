"""斜杠命令注册表 + dispatch 行为。

为了不依赖真 Repl，测试用一个轻量 _StubRepl 暴露 slash 需要的最小接口：
- console（捕输出）
- thread_id（被 /clear 重置）
- renderer / renderer_factory（被 /clear 换）
"""

from __future__ import annotations

from io import StringIO

from rich.console import Console

from agent_lg.cli.slash import dispatch


class _DummyRenderer:
    pass


class _StubRepl:
    def __init__(self) -> None:
        self.out = StringIO()
        self.console = Console(file=self.out, force_terminal=False, no_color=True)
        self.thread_id = "old-thread"
        self.renderer = _DummyRenderer()
        self.renderer_factory = lambda: _DummyRenderer()


def test_dispatch_exit_returns_true() -> None:
    repl = _StubRepl()
    assert dispatch("/exit", repl) is True


def test_dispatch_clear_resets_thread_and_renderer() -> None:
    repl = _StubRepl()
    old_thread = repl.thread_id
    old_renderer = repl.renderer
    result = dispatch("/clear", repl)
    assert result is False
    assert repl.thread_id != old_thread
    assert repl.renderer is not old_renderer


def test_dispatch_help_prints_command_list() -> None:
    repl = _StubRepl()
    result = dispatch("/help", repl)
    assert result is False
    output = repl.out.getvalue()
    for name in ("exit", "clear", "help"):
        assert name in output


def test_dispatch_unknown_prints_error() -> None:
    repl = _StubRepl()
    result = dispatch("/foo", repl)
    assert result is False
    assert "未知命令" in repl.out.getvalue()


def test_dispatch_slash_with_only_whitespace_does_not_crash() -> None:
    """`/   ` 不应让 REPL 崩——应该走未知命令分支。"""
    repl = _StubRepl()
    result = dispatch("/   ", repl)
    assert result is False
    assert "未知命令" in repl.out.getvalue()
