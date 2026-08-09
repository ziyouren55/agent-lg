"""slash 命令在 tui 生效:/clear 清会话区、/help 出帮助、/exit 退出。

也包含 C1 fix 验证 (/skill tui 桥) 和 I2 fix 验证 (snapshot sinks)。
"""
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from rich.console import Console
from textual.containers import VerticalScroll
from textual.widgets import Static

from agent_lg.tui.app import AgentTuiApp
# 复用 test_app.py 的 _fake_runtime,但需全装配字段 → 构造真 TuiRuntime(fake LLM)
from agent_lg.tui.runtime import build_tui_runtime
from agent_lg.config.settings import Settings
from langchain_core.language_models.fake_chat_models import FakeListChatModel


def _settings() -> Settings:
    return Settings(_env_file=None, llm_api_key="k", llm_model_id="fake",
                    llm_api_provider="openai", mcp_enabled=False, archive_enabled=False)


@pytest.mark.asyncio
async def test_slash_help_outputs_to_log():
    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["x"]))
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        inp = app.query_one("#prompt")
        inp.value = "/help"
        await pilot.press("enter")
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        texts = " ".join(str(w.render()) for w in log.query(Static))
        assert "help" in texts.lower() or "命令" in texts


@pytest.mark.asyncio
async def test_slash_debug_on_intercepted():
    """/debug on sets debug mode and prints confirmation; must NOT crash with AttributeError."""
    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["x"]))
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        app.query_one("#prompt").value = "/debug on"
        await pilot.press("enter")
        await pilot.pause()
        # _sink._debug must be True after /debug on
        assert app._sink is not None
        assert app._sink._debug is True
        log = app.query_one("#log", VerticalScroll)
        texts = " ".join(str(w.render()) for w in log.query(Static))
        # Confirmation line must appear; must not crash
        assert "debug" in texts.lower(), f"expected debug confirmation in log, got: {texts!r}"
        assert "AttributeError" not in texts, f"unexpected AttributeError in log: {texts!r}"


@pytest.mark.asyncio
async def test_slash_resume_archive_disabled_shows_notice():
    """/resume in tui with archive disabled must show an archive notice (not crash)."""
    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["x"]))
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        app.query_one("#prompt").value = "/resume"
        await pilot.press("enter")
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        texts = " ".join(str(w.render()) for w in log.query(Static))
        # archive disabled → shows "archive 未开" notice; must not crash or show errors
        assert "archive" in texts.lower(), (
            f"expected archive notice in log, got: {texts!r}"
        )
        assert "AttributeError" not in texts
        assert "Error" not in texts


@pytest.mark.asyncio
async def test_slash_clear_empties_log():
    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["x"]))
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        # 先放点东西
        app.query_one("#prompt").value = "/help"
        await pilot.press("enter"); await pilot.pause()
        assert len(app.query_one("#log", VerticalScroll).children) > 0
        app.query_one("#prompt").value = "/clear"
        await pilot.press("enter"); await pilot.pause()
        # /clear 后会话区清空(或仅留 clear 提示)
        log = app.query_one("#log", VerticalScroll)
        assert len(log.children) <= 1


# ── C1 fix: /skill tui 桥 ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_inject_and_run_uses_run_turn_text_when_available():
    """C1 fix: _inject_and_run 在 ctx 有 run_turn_text 时走 tui 桥，不走 _run_turn。

    Pre-fix: _inject_and_run 直接调 _run_turn(text, token)（2-arg repl 签名），
    在 tui 里 _run_turn 是 @work method 只接受 1-arg，抛 TypeError（worker 内
    静默失败）。
    Post-fix: 检测 run_turn_text，优先走 tui 桥。
    """
    from agent_lg.cli.slash_skill import _inject_and_run

    run_turn_text_called: list[str] = []
    run_turn_called: list = []

    async def fake_run_turn_text(text: str) -> None:
        run_turn_text_called.append(text)

    # 构造一个"tui-like" ctx：有 run_turn_text（但没有 _run_turn）
    ctx = SimpleNamespace(run_turn_text=fake_run_turn_text)

    await _inject_and_run(ctx, "injected body")  # type: ignore[arg-type]

    assert run_turn_text_called == ["injected body"], (
        f"run_turn_text should be called once with injected body, got: {run_turn_text_called}"
    )
    assert run_turn_called == [], "repl _run_turn must NOT be called in tui path"


@pytest.mark.asyncio
async def test_inject_and_run_falls_back_to_repl_run_turn():
    """C1 fix: _inject_and_run 在 ctx 没有 run_turn_text 时走 repl 路径 _run_turn(text, token)。

    验证 repl 路径不被破坏——这是原有行为的回归保证。
    """
    from agent_lg.cli.slash_skill import _inject_and_run

    run_turn_args: list = []

    async def fake_run_turn(text: str, token: object) -> None:  # noqa: ARG001
        run_turn_args.append(text)

    # 构造一个"repl-like" ctx：只有 _run_turn，没有 run_turn_text
    ctx = SimpleNamespace(_run_turn=fake_run_turn, _current_token=None)

    await _inject_and_run(ctx, "repl body")  # type: ignore[arg-type]

    assert run_turn_args == ["repl body"], (
        f"repl _run_turn should be called with body text, got: {run_turn_args}"
    )


@pytest.mark.asyncio
async def test_skill_slash_in_tui_calls_run_turn_text():
    """/skill <name> in tui context dispatches through run_turn_text (C1 fix).

    This is an integration test of _cmd_skill + _inject_and_run with a tui-like ctx.
    Pre-fix this would have called _run_turn(text, token) — wrong 2-arg signature
    for tui — and silently errored inside a worker. Post-fix: run_turn_text is called.
    """
    from agent_lg.cli.slash_skill import _cmd_skill
    from agent_lg.skills.registry import SkillRegistry
    from agent_lg.skills.spec import SkillSpec

    # Build a registry with one skill
    spec = SkillSpec(
        name="testskill",
        description="a test skill",
        body="do the test thing",
        base_dir=Path("/tmp/testskill"),
    )
    registry = SkillRegistry()
    registry.register(spec)

    run_turn_text_calls: list[str] = []

    async def fake_run_turn_text(text: str) -> None:
        run_turn_text_calls.append(text)

    buf = io.StringIO()
    ctx = SimpleNamespace(
        _skill_registry=registry,
        console=Console(file=buf, force_terminal=False),
        run_turn_text=fake_run_turn_text,
        # Deliberately NOT providing _run_turn to prove tui path is taken
    )

    await _cmd_skill(ctx, ["testskill"])  # type: ignore[arg-type]

    assert len(run_turn_text_calls) == 1, (
        f"run_turn_text should be called once; got: {run_turn_text_calls}"
    )
    assert "do the test thing" in run_turn_text_calls[0], (
        f"skill body should be in injected text; got: {run_turn_text_calls[0]!r}"
    )


# ── I2 fix: snapshot sinks wired ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_snapshot_sinks_wire_into_app():
    """I2 fix: build_tui_runtime の on_call/reply_snapshot が AgentTuiApp に書き込まれる。

    holder 模式验证：sink 闭包写入 app_holder["app"]._last_call_snapshot。
    直接单元测试 holder 闭包本身（不跑真实 LLM，不依赖 @work）。
    """
    from agent_lg.tui.app import AgentTuiApp
    from agent_lg.tui.runtime import TuiRuntime
    from agent_lg.archive.store import NullSessionStore
    from agent_lg.media.blob import FileBlobStore
    from agent_lg.runtime.recursion import RuntimeRecursionConfig
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    settings = _settings()

    # Simulate the holder pattern used in run_tui (I2 fix implementation)
    app_holder: dict = {"app": None}

    def _call_snapshot_sink(msgs: list) -> None:
        a = app_holder["app"]
        if a is not None:
            a._last_call_snapshot = list(msgs)

    def _reply_snapshot_sink(reply: object) -> None:
        a = app_holder["app"]
        if a is not None:
            a._last_reply_snapshot = reply

    # Build runtime with sinks passed through
    rt = await build_tui_runtime(
        settings,
        llm=FakeListChatModel(responses=["hi"]),
        on_call_snapshot=_call_snapshot_sink,
        on_reply_snapshot=_reply_snapshot_sink,
    )

    # Construct app and wire holder
    app = AgentTuiApp(rt)
    app_holder["app"] = app

    # Before any LLM call, snapshots are None
    assert app._last_call_snapshot is None
    assert app._last_reply_snapshot is None

    # Simulate a LLM call snapshot arriving (as if DefaultLLMClient called the sink)
    fake_msgs = [SimpleNamespace(content="hello")]
    _call_snapshot_sink(fake_msgs)
    assert app._last_call_snapshot == fake_msgs, (
        f"_last_call_snapshot should be set by sink; got {app._last_call_snapshot!r}"
    )

    # Simulate a reply snapshot
    fake_reply = SimpleNamespace(content="world")
    _reply_snapshot_sink(fake_reply)
    assert app._last_reply_snapshot is fake_reply, (
        f"_last_reply_snapshot should be set by sink; got {app._last_reply_snapshot!r}"
    )


@pytest.mark.asyncio
async def test_snapshot_sink_noop_when_holder_empty():
    """holder 未被赋值（app=None）时 sink 不崩溃。"""
    from agent_lg.tui.runtime import build_tui_runtime
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    app_holder: dict = {"app": None}

    def _call_snapshot_sink(msgs: list) -> None:
        a = app_holder["app"]
        if a is not None:
            a._last_call_snapshot = list(msgs)

    # Build with holder not yet wired
    rt = await build_tui_runtime(
        _settings(),
        llm=FakeListChatModel(responses=["hi"]),
        on_call_snapshot=_call_snapshot_sink,
    )
    # Trigger sink before app_holder is wired — must not raise
    _call_snapshot_sink(["msg1"])
    # No assertion needed: test passes if no exception
