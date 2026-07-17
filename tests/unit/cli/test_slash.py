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


# ---------------------------------------------------------------------------
# /resume /sessions slash 命令单测
#
# /resume 逻辑:二次确认 → picker → 锁切换。走 monkey-patch resolve_by_picker
# 避免真跑 pt Application。
# ---------------------------------------------------------------------------

from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from agent_lg.archive.index import SessionIndexEntry
from agent_lg.archive.loader import LoadedSession
from agent_lg.archive.store import JsonlSessionStore


def _make_loaded_session(thread_id: str) -> LoadedSession:
    now = datetime.now(timezone.utc)
    return LoadedSession(
        thread_id=thread_id,
        parts=[],
        index_entry=SessionIndexEntry(
            thread_id=thread_id,
            created_at=now,
            updated_at=now,
            title="t",
            part_count=0,
            last_part_id="",
        ),
        lock_stack=ExitStack(),
    )


@pytest.mark.asyncio
async def test_cmd_resume_user_declines_confirmation(minimal_repl_kwargs, monkeypatch) -> None:
    """二次确认 = n → 不切换,当前 thread 保留。"""
    from agent_lg.cli.repl import Repl
    from agent_lg.cli.slash import _COMMANDS

    repl = Repl(**minimal_repl_kwargs, session_store=JsonlSessionStore(Path("/tmp")))
    old_tid = repl.thread_id

    # patch confirm 返 False → 不切换
    with patch("agent_lg.cli.slash.confirm", new=AsyncMock(return_value=False)):
        result = await _COMMANDS["resume"](repl, [])

    assert result is False  # 不 exit
    assert repl.thread_id == old_tid  # 未切换


@pytest.mark.asyncio
async def test_cmd_resume_picker_returns_none(minimal_repl_kwargs, monkeypatch) -> None:
    """确认 y 后 picker 返 None(用户 Esc)→ 不切换。"""
    from agent_lg.cli.repl import Repl
    from agent_lg.cli.slash import _COMMANDS

    repl = Repl(**minimal_repl_kwargs, session_store=JsonlSessionStore(Path("/tmp")))
    old_tid = repl.thread_id

    with patch("agent_lg.cli.slash.confirm", new=AsyncMock(return_value=True)), \
         patch("agent_lg.cli.slash.resolve_by_picker", new=AsyncMock(return_value=None)):
        result = await _COMMANDS["resume"](repl, [])

    assert result is False
    assert repl.thread_id == old_tid


@pytest.mark.asyncio
async def test_cmd_resume_switches_thread_and_swaps_locks(minimal_repl_kwargs) -> None:
    """确认 y + picker 返 loaded → 切 thread_id,先接管新锁再释放旧锁。"""
    from agent_lg.cli.repl import Repl
    from agent_lg.cli.slash import _COMMANDS

    repl = Repl(**minimal_repl_kwargs, session_store=JsonlSessionStore(Path("/tmp")))
    # 造一个"旧锁"挂在 repl 上
    old_stack = ExitStack()
    close_called = []
    old_stack.callback(lambda: close_called.append("old"))
    repl._resume_lock_stack = old_stack

    new_loaded = _make_loaded_session("new_" + "0" * 28)
    old_thread = repl.thread_id
    apply_mock = AsyncMock(return_value=None)

    with patch("agent_lg.cli.slash.confirm", new=AsyncMock(return_value=True)), \
         patch("agent_lg.cli.slash.resolve_by_picker",
               new=AsyncMock(return_value=new_loaded)), \
         patch("agent_lg.cli.slash.apply_to_checkpointer",
               new=apply_mock):
        result = await _COMMANDS["resume"](repl, [])

    assert result is False
    assert repl.thread_id == new_loaded.thread_id
    assert repl._resume_lock_stack is new_loaded.lock_stack
    assert close_called == ["old"]  # 旧锁被释放
    # 回归防护:apply 必须灌到**新** thread_id 的 slot,不是旧的。
    # 否则历史 transcript 写进旧 session slot,切到新 thread_id 后新 slot 为空 →
    # 上下文全丢(手测 2026-07-09 发现的真 bug)。
    apply_config = apply_mock.await_args.args[2]
    assert apply_config["configurable"]["thread_id"] == new_loaded.thread_id
    assert apply_config["configurable"]["thread_id"] != old_thread


@pytest.mark.asyncio
async def test_cmd_sessions_delegates_to_command(minimal_repl_kwargs) -> None:
    """/sessions 走 list_sessions_command 打表。"""
    from agent_lg.cli.repl import Repl
    from agent_lg.cli.slash import _COMMANDS

    repl = Repl(**minimal_repl_kwargs, session_store=JsonlSessionStore(Path("/tmp")))

    with patch("agent_lg.cli.slash.list_sessions_command",
               return_value=0) as mock_cmd:
        result = await _COMMANDS["sessions"](repl, [])

    assert result is False
    mock_cmd.assert_called_once_with(repl.session_store, repl.console)


@pytest.mark.asyncio
async def test_cmd_sessions_disabled_prints_not_enabled(minimal_repl_kwargs) -> None:
    """archive 禁用(默认 NullSessionStore)时 /sessions 打印 "archive not enabled"，
    不调 list_sessions_command。直接覆盖 guard 的 disabled 分支。"""
    from agent_lg.cli.repl import Repl
    from agent_lg.cli.slash import _COMMANDS

    out = StringIO()
    kwargs = {**minimal_repl_kwargs, "console": Console(file=out, force_terminal=False, no_color=True)}
    # 不传 session_store → Repl 默认 NullSessionStore
    repl = Repl(**kwargs)

    with patch("agent_lg.cli.slash.list_sessions_command") as mock_cmd:
        result = await _COMMANDS["sessions"](repl, [])

    assert result is False
    mock_cmd.assert_not_called()
    assert "archive not enabled" in out.getvalue()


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


# ---------------------------------------------------------------------------
# Finding 1 + 2 guard 测试: /resume 异常路径不崩 REPL
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cmd_resume_apply_invalid_update_error_returns_false_no_state_change(
    minimal_repl_kwargs,
) -> None:
    """Finding 1: apply_to_checkpointer 抛 InvalidUpdateError → return False,
    thread_id 不变, 无锁泄漏 (新锁已被 close)。
    """
    from langgraph.errors import InvalidUpdateError

    from agent_lg.cli.repl import Repl
    from agent_lg.cli.slash import _COMMANDS

    repl = Repl(**minimal_repl_kwargs, session_store=JsonlSessionStore(Path("/tmp")))
    original_tid = repl.thread_id

    new_loaded = _make_loaded_session("newthread" + "0" * 23)
    new_lock_closed: list[str] = []
    new_loaded.lock_stack.callback(lambda: new_lock_closed.append("closed"))

    with (
        patch("agent_lg.cli.slash.confirm", new=AsyncMock(return_value=True)),
        patch(
            "agent_lg.cli.slash.resolve_by_picker",
            new=AsyncMock(return_value=new_loaded),
        ),
        patch(
            "agent_lg.cli.slash.apply_to_checkpointer",
            new=AsyncMock(side_effect=InvalidUpdateError("Ambiguous update")),
        ),
    ):
        result = await _COMMANDS["resume"](repl, [])

    assert result is False, "command should return False, not exit REPL"
    assert repl.thread_id == original_tid, "thread_id must not change on failure"
    # 新锁必须被 close（无泄漏）
    assert new_lock_closed == ["closed"], "new lock must be closed on apply failure"
    # 旧 lock_stack 保持不变（None，因为 Repl 初始 resume_from=None）
    assert repl._resume_lock_stack is None


@pytest.mark.asyncio
async def test_cmd_resume_resolve_session_lock_error_returns_false_no_state_change(
    minimal_repl_kwargs,
) -> None:
    """Finding 2: resolve_by_picker 抛 SessionLockError → return False,
    thread_id 不变 (比如选中了当前 session 且 exclude 过滤未生效的兜底路径)。
    """
    from agent_lg.cli.repl import Repl
    from agent_lg.cli.slash import _COMMANDS
    from agent_lg.errors import SessionLockError

    repl = Repl(**minimal_repl_kwargs, session_store=JsonlSessionStore(Path("/tmp")))
    original_tid = repl.thread_id

    with (
        patch("agent_lg.cli.slash.confirm", new=AsyncMock(return_value=True)),
        patch(
            "agent_lg.cli.slash.resolve_by_picker",
            new=AsyncMock(side_effect=SessionLockError("already locked")),
        ),
    ):
        result = await _COMMANDS["resume"](repl, [])

    assert result is False, "command should return False, not exit REPL"
    assert repl.thread_id == original_tid, "thread_id must not change"


@pytest.mark.asyncio
async def test_cmd_resume_excludes_current_session_from_picker(
    minimal_repl_kwargs,
) -> None:
    """Finding 2 (nice-to-have): resolve_by_picker 被调时排除了当前 session thread_id。"""
    from agent_lg.cli.repl import Repl
    from agent_lg.cli.slash import _COMMANDS

    repl = Repl(**minimal_repl_kwargs, session_store=JsonlSessionStore(Path("/tmp")))
    current_tid = repl.thread_id

    captured_exclude: list = []

    async def _fake_picker(session_store, console, *, exclude_thread_ids=None):
        captured_exclude.append(exclude_thread_ids)
        return None  # 用户取消

    with (
        patch("agent_lg.cli.slash.confirm", new=AsyncMock(return_value=True)),
        patch("agent_lg.cli.slash.resolve_by_picker", new=_fake_picker),
    ):
        await _COMMANDS["resume"](repl, [])

    assert captured_exclude == [{current_tid}], (
        "resolve_by_picker must receive exclude_thread_ids={current thread_id}"
    )
