"""斜杠命令注册表 + dispatch 行为。

为了不依赖真 Repl，测试用一个轻量 _StubRepl 暴露 slash 需要的最小接口：
- console（捕输出）
- thread_id（被 /clear 重置）
- renderer / renderer_factory（被 /clear 换）
"""

from __future__ import annotations

import asyncio
from io import StringIO

import pytest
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
    assert handled is False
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


async def test_slash_rag_build_no_args_warns() -> None:
    repl = _StubRepl()
    handled = await dispatch("/rag-build", repl)
    assert handled is False
    assert "至少一个 source" in repl.out.getvalue()


async def test_slash_rag_build_non_dir_warns(tmp_path) -> None:
    repl = _StubRepl()
    bad = tmp_path / "not-a-dir"  # 不创建
    handled = await dispatch(f"/rag-build {bad}", repl)
    assert handled is False
    assert "不是目录" in repl.out.getvalue()


async def test_slash_rag_build_success_invokes_build_index(
    tmp_path, monkeypatch
) -> None:
    """正常路径：stub build_index 验参数透传 + stats 打印。"""
    from agent_lg.rag.indexer import BuildStats

    src = tmp_path / "docs"
    src.mkdir()

    captured: dict = {}

    def fake_build_index(sources, *, settings, rebuild):
        captured["sources"] = sources
        captured["rebuild"] = rebuild
        return BuildStats(added=3, deleted=1, unchanged=10)

    class FakeSettings:
        chroma_path = tmp_path / ".chroma"

    monkeypatch.setattr("agent_lg.rag.indexer.build_index", fake_build_index)
    monkeypatch.setattr("agent_lg.rag.settings.RagSettings", FakeSettings)

    repl = _StubRepl()
    handled = await dispatch(f"/rag-build {src} --rebuild", repl)
    assert handled is False
    assert captured["sources"] == [src]
    assert captured["rebuild"] is True

    out = repl.out.getvalue()
    assert "+3" in out and "-1" in out and "=10" in out


async def test_slash_rag_build_settings_failure_prints_hint(
    tmp_path, monkeypatch
) -> None:
    """RagSettings 实例化失败 → 打提示，不抛、不调 build_index。"""
    src = tmp_path / "docs"
    src.mkdir()

    class FakeSettings:
        def __init__(self) -> None:
            raise RuntimeError("missing RAG_EMBEDDING_API_KEY")

    called = []

    def fake_build_index(*a, **kw):
        called.append(True)
        return None

    monkeypatch.setattr("agent_lg.rag.settings.RagSettings", FakeSettings)
    monkeypatch.setattr("agent_lg.rag.indexer.build_index", fake_build_index)

    repl = _StubRepl()
    handled = await dispatch(f"/rag-build {src}", repl)
    assert handled is False
    assert "RagSettings" in repl.out.getvalue()
    assert called == []  # build_index 未被调到


@pytest.mark.asyncio
async def test_context_command_dumps_precision_metadata(
    tmp_path,
    monkeypatch,
) -> None:
    """/context dump 文件头部含 'tiktoken' 或 '粗估' 元信息。"""
    from io import StringIO
    from langchain_core.messages import HumanMessage, SystemMessage
    from rich.console import Console
    from agent_lg.cli.slash import dispatch

    monkeypatch.chdir(tmp_path)

    class _FakeSettings:
        log_dir = str(tmp_path / "logs")
        token_estimate_calibration: float = 1.0

    class _FakeRepl:
        def __init__(self):
            out = StringIO()
            self.console = Console(file=out, force_terminal=False, no_color=True)
            self.settings = _FakeSettings()
            self.thread_id = "test"
            self._last_input_tokens = 100
            self._last_call_snapshot = [
                SystemMessage(content="system"),
                HumanMessage(content="hello"),
            ]
            self._last_reply_snapshot = None
            # /context 的"精度"行现在走 estimate_tokens(transcript, tools_schema_text,
            # system_prompt_text), 与 REPL toolbar 同口径 — fake 版最小构造这三个字段。
            from agent_lg.transcript.parts import UserText
            self._last_transcript = [UserText(content="hello")]
            self._tools_schema_text: str | None = None
            self._system_prompt_text = "system"

    repl = _FakeRepl()
    await dispatch("/context", repl)  # type: ignore[arg-type]

    log_dir = tmp_path / "logs" / "context"
    files = list(log_dir.glob("context_*.txt"))
    assert len(files) == 1
    text = files[0].read_text()
    assert "precision:" in text
    assert "calibration=" in text or "粗估" in text
