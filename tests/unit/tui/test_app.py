"""AgentTuiApp 测试：输入提交起 turn、ESC 中止、Ctrl+C 退出。

turn worker 里的 run_turn 用假 async gen 注入（假的是上游 agent 产出，
不是 sink 渲染契约本身 → 不违反红线1；渲染契约在 test_event_sink 测）。
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_lg.archive.store import NullSessionStore
from agent_lg.config.settings import Settings
from agent_lg.media.blob import FileBlobStore
from agent_lg.runtime.recursion import RuntimeRecursionConfig
from agent_lg.skills.registry import SkillRegistry
from agent_lg.skills.spec import SkillSpec
from agent_lg.tui.app import AgentTuiApp
from agent_lg.tui.runtime import TuiRuntime
from agent_lg.tui.widgets import UserMessage


def _fake_settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key="k",
        llm_model_id="fake",
        llm_api_provider="openai",
        mcp_enabled=False,
        archive_enabled=False,
    )


def _fake_runtime() -> TuiRuntime:
    """TuiRuntime 占位——run_turn 被 monkeypatch，字段只需存在即可。"""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from pathlib import Path

    settings = _fake_settings()
    return TuiRuntime(
        app=SimpleNamespace(),
        thread_id="tid-test",
        settings=settings,
        blob_store=FileBlobStore(Path("/tmp/agent-lg-test")),
        llm=FakeListChatModel(responses=["hi"]),
        session_store=NullSessionStore(),
        recursion_config=RuntimeRecursionConfig.from_settings(settings),
        system_prompt_text="(test)",
        tools_schema_text=None,
    )


@pytest.mark.asyncio
async def test_submit_mounts_user_message(monkeypatch):
    # 桩 run_turn：yield 一个 start + end，不真跑 graph。
    async def _fake_run_turn(app, text, **kwargs):
        yield {"event": "on_chat_model_start", "data": {}}
        yield {"event": "on_chat_model_end", "data": {"output": None}}

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)
    app = AgentTuiApp(_fake_runtime())
    async with app.run_test() as pilot:
        await pilot.press(*"hello")
        await pilot.press("enter")
        await pilot.pause()
        from textual.containers import VerticalScroll
        log = app.query_one("#log", VerticalScroll)
        msgs = log.query(UserMessage)
        assert len(msgs) == 1
        # Static has no .renderable; use str(w.render()) to get plain text
        assert "hello" in str(msgs.first().render())


@pytest.mark.asyncio
async def test_escape_cancels_token(monkeypatch):
    started = {"token": None}

    async def _slow_run_turn(app, text, **kwargs):
        started["token"] = kwargs.get("token")
        yield {"event": "on_chat_model_start", "data": {}}
        # 模拟长时间运行：等被取消
        import asyncio
        await asyncio.sleep(5)

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _slow_run_turn)
    app = AgentTuiApp(_fake_runtime())
    async with app.run_test() as pilot:
        await pilot.press(*"hi")
        await pilot.press("enter")
        await pilot.pause()
        assert started["token"] is not None
        await pilot.press("escape")
        await pilot.pause()
        assert started["token"].cancelled is True


@pytest.mark.asyncio
async def test_escape_mid_stream_stops_stream_no_leak(monkeypatch):
    """ESC mid-stream 之后，TuiEventSink._stream 必须清零（无泄漏的 MarkdownStream）。

    验证根治 finding #1：worker.cancel 硬中断路径下 finally 清理流。
    """
    import asyncio

    async def _mid_stream_run_turn(app, text, **kwargs):
        yield {"event": "on_chat_model_start", "data": {}}
        chunk = SimpleNamespace(content=[{"type": "text", "text": "半", "index": 0}])
        yield {"event": "on_chat_model_stream", "data": {"chunk": chunk}}
        await asyncio.sleep(5)  # 卡在流中间，直到被 cancel

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _mid_stream_run_turn)
    tui_app = AgentTuiApp(_fake_runtime())
    async with tui_app.run_test() as pilot:
        await pilot.press(*"hi")
        await pilot.press("enter")
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        # 等待 finally 中的 close_stream 完成（最多 ~1s）
        for _ in range(20):
            if tui_app._sink is not None and tui_app._sink._stream is None:
                break
            await pilot.pause(0.05)
        assert tui_app._sink is not None
        assert tui_app._sink._stream is None, (
            "ESC mid-stream 后仍有残留的 MarkdownStream：后台任务泄漏"
        )


# ── /<skillname> 直触发测试 ───────────────────────────────────────────────────


def _runtime_with_skill() -> TuiRuntime:
    """_fake_runtime() + 含 user-invocable skill 的 SkillRegistry。"""
    rt = _fake_runtime()
    reg = SkillRegistry()
    reg.register(
        SkillSpec(
            name="mytool",
            description="d",
            body="SKILL BODY $ARGUMENTS",
            base_dir=Path("/tmp/s"),
            user_invocable=True,
        )
    )
    # TuiRuntime 是 dataclass，skill_registry 字段默认 None——直接 setattr 覆盖
    object.__setattr__(rt, "skill_registry", reg)
    return rt


@pytest.mark.asyncio
async def test_slash_skillname_triggers_skill(monkeypatch):
    """/<skillname> [args] 应注入 skill body（$ARGUMENTS 替换）并起 turn（_run_turn）。

    dispatch 路径：on_input_submitted → build_skill_injection → _run_turn(injected)。
    验证：run_turn（graph runner）收到含替换后 skill body 的文本。
    """
    captured: dict = {}

    async def _fake_run_turn(agent_app, text, **kwargs):
        captured["text"] = text
        yield {"event": "on_chat_model_start", "data": {}}
        yield {"event": "on_chat_model_end", "data": {"output": None}}

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)

    app = AgentTuiApp(_runtime_with_skill())
    async with app.run_test() as pilot:
        await pilot.press(*"/mytool foo")
        await pilot.press("enter")
        await pilot.pause()
        assert "SKILL BODY foo" in captured.get("text", ""), (
            f"expected skill body with substituted args; got: {captured.get('text')!r}"
        )


# ── /resume 分派测试 ──────────────────────────────────────────────────────────


def _fake_settings_archive() -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key="k",
        llm_model_id="fake",
        llm_api_provider="openai",
        mcp_enabled=False,
        archive_enabled=True,
    )


def _fake_runtime_with_store(store) -> TuiRuntime:
    """archive-enabled TuiRuntime，注入任意 session_store。"""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    settings = _fake_settings_archive()
    rt = TuiRuntime(
        app=SimpleNamespace(),
        thread_id="current-tid",
        settings=settings,
        blob_store=FileBlobStore(Path("/tmp/agent-lg-test")),
        llm=FakeListChatModel(responses=["hi"]),
        session_store=store,
        recursion_config=RuntimeRecursionConfig.from_settings(settings),
        system_prompt_text="(test)",
        tools_schema_text=None,
    )
    return rt


@pytest.mark.asyncio
async def test_resume_archive_disabled_shows_notice(monkeypatch):
    """/resume 在 archive 未开（NullSessionStore）时显示 notice，不弹 modal。"""
    from agent_lg.tui.resume_modal import ResumeModal

    app = AgentTuiApp(_fake_runtime())  # uses NullSessionStore + archive_enabled=False
    async with app.run_test() as pilot:
        await pilot.press(*"/resume")
        await pilot.press("enter")
        await pilot.pause()
        assert not isinstance(app.screen, ResumeModal), (
            "archive disabled: ResumeModal should NOT be pushed"
        )


@pytest.mark.asyncio
async def test_resume_with_entries_pushes_modal(monkeypatch):
    """/resume 有可用会话时弹 ResumeModal（分派通路，不绕过 /resume dispatch）。"""
    import datetime
    from contextlib import ExitStack
    from unittest.mock import MagicMock

    from agent_lg.archive.index import SessionIndexEntry
    from agent_lg.archive.loader import LoadedSession
    from agent_lg.tui.resume_modal import ResumeModal

    now = datetime.datetime(2026, 8, 9, tzinfo=datetime.timezone.utc)
    entry = SessionIndexEntry(
        thread_id="other123" + "0" * 24,  # 32 chars
        created_at=now, updated_at=now,
        title="t", part_count=2, last_part_id="p",
    )
    target_tid = entry.thread_id

    class _FakeStore:
        def list_sessions(self):
            return [entry]
        def load_for_resume(self, tid):
            raise AssertionError("load_for_resume should not be called in dispatch test")

    rt = _fake_runtime_with_store(_FakeStore())

    # Monkeypatch load_for_resume at module level so _on_resume_pick can find it;
    # we only test that the modal is pushed (not the apply path) in this test.
    # load_for_resume is lazy-imported inside _on_resume_pick, patch the source module.
    fake_loaded = LoadedSession(
        thread_id=target_tid,
        parts=[],
        index_entry=entry,
        lock_stack=MagicMock(spec=ExitStack),
    )
    monkeypatch.setattr("agent_lg.archive.loader.load_for_resume",
                        lambda _dir, _tid: fake_loaded)
    monkeypatch.setattr("agent_lg.tui.app.apply_to_checkpointer",
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("apply not expected")),
                        raising=False)

    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        await pilot.press(*"/resume")
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ResumeModal), (
            f"expected ResumeModal to be pushed; got {type(app.screen)}"
        )


@pytest.mark.asyncio
async def test_resume_apply_and_swap(monkeypatch):
    """/resume 选中会话后 apply_to_checkpointer 被调用，thread_id 更新。"""
    import asyncio
    import datetime
    from contextlib import ExitStack
    from unittest.mock import MagicMock

    from agent_lg.archive.index import SessionIndexEntry
    from agent_lg.archive.loader import LoadedSession
    from agent_lg.tui.resume_modal import ResumeModal

    now = datetime.datetime(2026, 8, 9, tzinfo=datetime.timezone.utc)
    target_tid = "other123" + "0" * 24  # 32 chars
    entry = SessionIndexEntry(
        thread_id=target_tid,
        created_at=now, updated_at=now,
        title="t", part_count=2, last_part_id="p",
    )

    class _FakeStore:
        def list_sessions(self):
            return [entry]

    rt = _fake_runtime_with_store(_FakeStore())

    # Build a fake LoadedSession with a real-ish lock_stack mock
    fake_lock = MagicMock(spec=ExitStack)
    fake_loaded = LoadedSession(
        thread_id=target_tid,
        parts=[],
        index_entry=entry,
        lock_stack=fake_lock,
    )

    # Patch load_for_resume (lazy-imported inside _on_resume_pick)
    monkeypatch.setattr("agent_lg.archive.loader.load_for_resume",
                        lambda _dir, _tid: fake_loaded)

    apply_calls: list = []

    async def _fake_apply(agent_app, loaded, config):
        apply_calls.append(loaded.thread_id)

    # apply_to_checkpointer is lazy-imported inside _on_resume_pick as
    # "from agent_lg.cli.resume import apply_to_checkpointer"
    # Patch at the source module so the local import picks it up.
    monkeypatch.setattr("agent_lg.cli.resume.apply_to_checkpointer", _fake_apply)

    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        # Type /resume and submit
        await pilot.press(*"/resume")
        await pilot.press("enter")
        await pilot.pause()
        # Modal should be visible
        assert isinstance(app.screen, ResumeModal), (
            f"expected ResumeModal; got {type(app.screen)}"
        )
        # Press enter to select first (and only) entry
        await pilot.press("enter")
        await pilot.pause()
        # Give the run_worker coroutine time to complete
        for _ in range(20):
            if apply_calls:
                break
            await pilot.pause(0.05)

        assert apply_calls == [target_tid], (
            f"apply_to_checkpointer not called with expected tid; got {apply_calls}"
        )
        assert app.thread_id == target_tid, (
            f"app.thread_id not updated; got {app.thread_id!r}"
        )


@pytest.mark.asyncio
async def test_builtin_command_not_treated_as_skill(monkeypatch):
    """/help は内置命令、即使有同名 skill 也不走 skill 注入（不起 turn）。"""
    captured: dict = {}

    async def _fake_run_turn(agent_app, text, **kwargs):
        captured["text"] = text
        yield {"event": "on_chat_model_start", "data": {}}
        yield {"event": "on_chat_model_end", "data": {"output": None}}

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)

    # 注册一个名为 "help" 的 skill（与内置命令同名）
    rt = _fake_runtime()
    reg = SkillRegistry()
    reg.register(
        SkillSpec(
            name="help",
            description="shadow",
            body="SHOULD NOT RUN",
            base_dir=Path("/tmp/help"),
            user_invocable=True,
        )
    )
    object.__setattr__(rt, "skill_registry", reg)

    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        await pilot.press(*"/help")
        await pilot.press("enter")
        await pilot.pause()
        # /help 走内置命令（_dispatch_slash），不起 turn，captured 应为空
        assert "SHOULD NOT RUN" not in captured.get("text", ""), (
            "/help 不应触发 skill 注入进 run_turn"
        )


# ── _resuming 竞态保护测试 ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_resuming_flag_blocks_turn_submission(monkeypatch):
    """_resuming=True 时提交普通输入不应起 turn worker（防 thread_id 切换前写错 slot）。

    直接在 app 上设 _resuming=True（模拟 apply_and_swap 还没提交），
    然后提交正常输入，验证 run_turn 没有被调用。
    被测契约 = on_input_submitted 的 _resuming guard，不绕过 dispatch 路径。
    """
    run_turn_called: list = []

    async def _fake_run_turn(agent_app, text, **kwargs):
        run_turn_called.append(text)
        yield {"event": "on_chat_model_start", "data": {}}
        yield {"event": "on_chat_model_end", "data": {"output": None}}

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)

    app = AgentTuiApp(_fake_runtime())
    async with app.run_test() as pilot:
        # 模拟 apply_and_swap 正在运行：_resuming = True
        app._resuming = True
        await pilot.press(*"hello world")
        await pilot.press("enter")
        await pilot.pause()
        # run_turn 不应被调用
        assert run_turn_called == [], (
            f"turn should be blocked while _resuming=True; got calls: {run_turn_called}"
        )
        # 恢复后可以正常发消息
        app._resuming = False
        await pilot.press(*"hello again")
        await pilot.press("enter")
        await pilot.pause()
        assert run_turn_called, "turn should fire after _resuming is cleared"


@pytest.mark.asyncio
async def test_slash_skillname_blocked_while_resuming(monkeypatch):
    """/<skillname> 在 _resuming=True 期间不应起 turn（防 thread_id 切换前写错 slot）。

    被测契约 = skill 分派分支的 _resuming guard（on_input_submitted 里）。
    只 fake 上游 run_turn（图运行器）；guard 逻辑本身真跑。
    """
    run_turn_called: list = []

    async def _fake_run_turn(agent_app, text, **kwargs):
        run_turn_called.append(text)
        yield {"event": "on_chat_model_start", "data": {}}
        yield {"event": "on_chat_model_end", "data": {"output": None}}

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)

    app = AgentTuiApp(_runtime_with_skill())
    async with app.run_test() as pilot:
        # 模拟 apply_and_swap 正在运行
        app._resuming = True
        await pilot.press(*"/mytool foo")
        await pilot.press("enter")
        await pilot.pause()
        assert run_turn_called == [], (
            f"skill turn should be blocked while _resuming=True; got: {run_turn_called}"
        )
        # 恢复后 skill 可以正常触发
        app._resuming = False
        await pilot.press(*"/mytool bar")
        await pilot.press("enter")
        await pilot.pause()
        assert any("SKILL BODY bar" in t for t in run_turn_called), (
            f"skill turn should fire after _resuming is cleared; got: {run_turn_called}"
        )


# ── /debug 分派测试 ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_debug_toggle(monkeypatch):
    """/debug on/off/toggle 正确驱动 _sink._debug。"""
    async def _fake_run_turn(agent_app, text, **kwargs):
        yield {"event": "on_chat_model_start", "data": {}}
        yield {"event": "on_chat_model_end", "data": {"output": None}}

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)

    app = AgentTuiApp(_fake_runtime())
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app._sink is not None
        assert app._sink._debug is False

        # /debug on → True
        await pilot.press(*"/debug on")
        await pilot.press("enter")
        await pilot.pause()
        assert app._sink._debug is True

        # /debug off → False
        await pilot.press(*"/debug off")
        await pilot.press("enter")
        await pilot.pause()
        assert app._sink._debug is False

        # /debug (no arg) → toggle: False→True
        await pilot.press(*"/debug")
        await pilot.press("enter")
        await pilot.pause()
        assert app._sink._debug is True


@pytest.mark.asyncio
async def test_debug_invalid_arg_prints_error(monkeypatch):
    """/debug <invalid> 打印错误行，不改变 _debug 状态。"""
    async def _fake_run_turn(agent_app, text, **kwargs):
        yield {"event": "on_chat_model_start", "data": {}}
        yield {"event": "on_chat_model_end", "data": {"output": None}}

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)

    app = AgentTuiApp(_fake_runtime())
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app._sink._debug is False

        await pilot.press(*"/debug maybe")
        await pilot.press("enter")
        await pilot.pause()
        # State must be unchanged
        assert app._sink._debug is False


@pytest.mark.asyncio
async def test_mount_error_with_bracketed_text_does_not_crash(monkeypatch):
    """回归：工具（grep/read）报错，异常文本含 [ ]（文件内容/正则/代码片段）时，
    _mount_error 的 f"[red]{msg}[/red]" 不能因非法 markup 让 Static 渲染期崩。

    根因：msg 里的方括号（如 'results[str]' / '[/dim]'）嵌进 [red] 装饰 → 非法
    markup。修复：_mount_error escape msg 后再嵌 [red]。
    """
    from agent_lg.errors import AgentError
    from textual.containers import VerticalScroll
    from textual.widgets import Static

    async def _raising_run_turn(app, text, **kwargs):
        yield {"event": "on_chat_model_start", "data": {}}
        # 模拟 grep/read 工具错误：消息含未配对方括号 + markup 元字符
        raise AgentError("grep 失败: pattern results[str] = [] 于 [/dim] 行")

    monkeypatch.setattr("agent_lg.tui.app.run_turn", _raising_run_turn)
    app = AgentTuiApp(_fake_runtime())
    async with app.run_test() as pilot:
        await pilot.press(*"grep something")
        await pilot.press("enter")
        await pilot.pause()
        for _ in range(40):
            if app._token is None:
                break
            await pilot.pause(0.05)
        log = app.query_one("#log", VerticalScroll)
        # 关键：强制渲染所有 Static（markup 渲染期解析）——不抛 MarkupError
        rendered = " ".join(str(w.render()) for w in log.query(Static))
        # 错误内容仍可见（escape 兜底，方括号字面呈现）
        assert "grep 失败" in rendered and "results" in rendered
