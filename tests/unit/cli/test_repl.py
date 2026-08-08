# tests/unit/cli/test_repl.py
"""REPL 行为测试。

策略：用 _FakeApp + _FakeRenderer 替代真 graph 与渲染器；用 _ScriptedInputSource
fake 实现 InputSource Protocol，按预设序列吐 lines / 抛异常。
不测 Rich 字符级渲染。

sigint guard 自身行为已搬到 test_stdin_source.py，本文件不再覆盖。
"""

from __future__ import annotations

import asyncio
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from io import StringIO
from typing import Any, AsyncIterator

import pytest
from rich.console import Console

from agent_lg.archive.index import SessionIndexEntry
from agent_lg.archive.loader import LoadedSession
from agent_lg.cli import repl as repl_mod
from agent_lg.cli.input_source import InputSource
from agent_lg.cli.repl import Repl
from agent_lg.errors import ConfigError
from agent_lg.transcript import (
    AssistantText,
    ToolCall,
    ToolResult,
    UserText,
)


class _FakeRenderer:
    def __init__(self) -> None:
        self.calls = 0
        self.finalize_calls = 0

    async def render(self, events: AsyncIterator[dict]) -> None:
        self.calls += 1
        async for _ in events:
            pass

    async def finalize(self) -> None:
        self.finalize_calls += 1


class _FakeApp:
    """REPL 测试用占位 app。

    新版 REPL 走 runtime.run_turn 而非直接 app.astream_events，所以这里
    astream_events 不该再被调到——一旦被调说明回归。`get_state` /
    `update_state` 仍保留，给 _cancel_current_turn 路径用。
    """

    def get_state(self, config: dict) -> Any:
        return type("S", (), {"values": {"transcript": []}})()

    def update_state(self, config: dict, values: dict) -> None:
        return None

    def astream_events(self, *args: Any, **kwargs: Any) -> AsyncIterator[dict]:
        raise AssertionError(
            "_FakeApp.astream_events 不应再被调到——REPL 现在走 runtime.run_turn"
        )


class _StatefulFakeApp:
    """带 get_state / update_state 的 fake app，模拟 LangGraph 状态。

    state.values["transcript"] 是 list[Part]。
    update_state 用 operator.add 的追加语义（这里直接 list extend）。
    """

    def __init__(self, initial_transcript: list) -> None:
        self._transcript = list(initial_transcript)
        self.update_calls: list[dict] = []

    def get_state(self, config: dict) -> Any:
        snap = type("S", (), {})()
        snap.values = {"transcript": list(self._transcript)}
        return snap

    def update_state(self, config: dict, values: dict) -> None:
        self.update_calls.append(values)
        new_parts = values.get("transcript", [])
        self._transcript.extend(new_parts)


class _ScriptedInputSource:
    """fake InputSource：按预设序列吐 lines / 抛异常。

    cancel_event 用 asyncio.Event 占位；测试如果要触发取消通过显式
    `source.cancel_event.set()` 实现。
    """

    def __init__(self, seq: list[Any]) -> None:
        self._seq = list(seq)
        self._cancel_event = asyncio.Event()
        self.closed = False

    async def read_line(self) -> str:
        if not self._seq:
            raise EOFError()
        v = self._seq.pop(0)
        if isinstance(v, BaseException):
            raise v
        return v

    @property
    def cancel_event(self) -> asyncio.Event:
        return self._cancel_event

    async def close(self) -> None:
        self.closed = True


def _make_repl(
    app: Any,
    renderer_factory: Any | None = None,
    source: InputSource | None = None,
) -> tuple[Repl, StringIO]:
    out = StringIO()
    console = Console(file=out, force_terminal=False, no_color=True)
    factory = renderer_factory or (lambda: _FakeRenderer())
    src = source if source is not None else _ScriptedInputSource([])
    return (
        Repl(app=app, console=console, renderer_factory=factory, source=src),
        out,
    )


def _install_fake_run_turn(
    monkeypatch: pytest.MonkeyPatch,
    *,
    raise_per_call: list[Exception | None] | None = None,
) -> list[dict[str, Any]]:
    """把 repl_mod.run_turn 替换成假货，返回 calls 列表。

    每次调用都 append 一条 {"app", "user_input", "thread_id", "token"};
    raise_per_call[i] 设了的话，第 i 次调用 yield 前 raise。
    """
    calls: list[dict[str, Any]] = []
    seq = list(raise_per_call or [])

    async def fake_run_turn(
        app: Any,
        user_input: str,
        *,
        thread_id: str | None = None,
        token: Any = None,
        sink: Any = None,
        recursion_config: Any = None,
        attachments: Any = None,
        session_store: Any = None,
    ):
        idx = len(calls)
        calls.append(
            {
                "app": app,
                "user_input": user_input,
                "thread_id": thread_id,
                "token": token,
            }
        )
        exc = seq[idx] if idx < len(seq) else None
        if exc is not None:
            raise exc
        return
        yield  # 让函数变成 async generator

    monkeypatch.setattr(repl_mod, "run_turn", fake_run_turn)
    return calls


@pytest.fixture
def minimal_repl_kwargs() -> dict:
    """提供 Repl 所需的最小必填参数 dict，用于 resume_from 参数单测。"""
    from unittest.mock import MagicMock

    from rich.console import Console

    from agent_lg.cli.input_source import InputSource

    app = MagicMock()
    console = Console(force_terminal=False)
    renderer_factory = MagicMock()
    source = MagicMock(spec=InputSource)
    return {
        "app": app,
        "console": console,
        "renderer_factory": renderer_factory,
        "source": source,
    }


@pytest.fixture
def scripted_input():
    """返回一个 builder：scripted_input([...]) -> _ScriptedInputSource。

    与旧版差异：旧版 patch PromptSession.prompt_async；新版直接返一个
    InputSource 实例，调用方传给 _make_repl(app, source=source)。
    """

    def install(seq: list[Any]) -> _ScriptedInputSource:
        return _ScriptedInputSource(seq)

    return install


async def test_repl_exits_on_slash_exit(scripted_input: Any) -> None:
    source = scripted_input(["/exit"])
    repl, _ = _make_repl(_FakeApp(), source=source)
    await repl.run()  # 应正常返回，不抛


async def test_repl_exits_on_eof(scripted_input: Any) -> None:
    source = scripted_input([EOFError()])
    repl, out = _make_repl(_FakeApp(), source=source)
    await repl.run()
    assert "bye" in out.getvalue()


async def test_repl_skips_blank_lines(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = scripted_input(["", "   ", "/exit"])
    calls = _install_fake_run_turn(monkeypatch)
    repl, _ = _make_repl(_FakeApp(), source=source)
    await repl.run()
    assert calls == []  # 空行不触发 run_turn


async def test_repl_runs_normal_turn(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = scripted_input(["hello agent", "/exit"])
    calls = _install_fake_run_turn(monkeypatch)
    fake_renderer = _FakeRenderer()
    repl, _ = _make_repl(
        _FakeApp(),
        renderer_factory=lambda: fake_renderer,
        source=source,
    )
    await repl.run()
    assert len(calls) == 1
    assert calls[0]["user_input"] == "hello agent"
    assert fake_renderer.calls == 1


async def test_repl_clear_starts_new_thread_id(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = scripted_input(["hi", "/clear", "hi again", "/exit"])
    calls = _install_fake_run_turn(monkeypatch)
    repl, _ = _make_repl(_FakeApp(), source=source)
    await repl.run()
    assert len(calls) == 2
    assert calls[0]["thread_id"] != calls[1]["thread_id"]
    assert calls[0]["thread_id"] is not None
    assert calls[1]["thread_id"] is not None


async def test_repl_clear_creates_new_renderer_instance(scripted_input: Any) -> None:
    source = scripted_input(["/clear", "/exit"])
    app = _FakeApp()
    instances: list[_FakeRenderer] = []

    def factory() -> _FakeRenderer:
        r = _FakeRenderer()
        instances.append(r)
        return r

    repl, _ = _make_repl(app, renderer_factory=factory, source=source)
    await repl.run()
    # 1 个初始 + 1 个 /clear 后
    assert len(instances) == 2
    assert instances[0] is not instances[1]


async def test_repl_handles_agent_error_with_friendly_panel(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = scripted_input(["hi", "/exit"])
    _install_fake_run_turn(
        monkeypatch,
        raise_per_call=[ConfigError("env missing")],
    )
    repl, out = _make_repl(_FakeApp(), source=source)
    await repl.run()
    text = out.getvalue()
    assert "ConfigError" in text or "env missing" in text


async def test_repl_cancelled_error_during_turn_cancels_and_returns_to_prompt(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """asyncio.run 下 SIGINT 到协程是 CancelledError 而非 KI。

    回归测试：旧版 except 只接 KI，导致真实 Ctrl+C 路径下 CancelledError
    一路冒到 asyncio.run，traceback 直接砸到终端。
    """
    import asyncio as _asyncio

    source = scripted_input(["q1", "/exit"])
    app = _FakeApp()
    repl, out = _make_repl(app, source=source)

    call_count = {"n": 0}

    async def fake_run_turn(prompt: str, token: Any = None) -> None:
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise _asyncio.CancelledError

    monkeypatch.setattr(repl, "_run_turn", fake_run_turn)
    await repl.run()  # 不应抛 CancelledError、不应抛 SystemExit

    text = out.getvalue()
    assert "任务已取消" in text


async def test_repl_idle_first_ctrl_c_does_not_exit(
    scripted_input: Any,
) -> None:
    """空闲提示符单击 Ctrl+C：不退出，只提示"再按一次退出"。

    防误触：单次手抖 Ctrl+C 不应让用户丢掉 REPL 会话与跨轮记忆。
    """
    source = scripted_input([KeyboardInterrupt(), "/exit"])
    repl, out = _make_repl(_FakeApp(), source=source)
    await repl.run()  # 不应抛 SystemExit
    text = out.getvalue()
    assert "再按一次" in text


async def test_repl_idle_double_ctrl_c_within_window_exits(
    scripted_input: Any,
) -> None:
    """空闲提示符 1 秒内连按两次 Ctrl+C：退出。

    历史修法: 原 _handle_idle_interrupt 双击时 raise SystemExit(0)。
    fix/ctrl-c-double-exit-anyio 改成 set self._should_exit = True + return —— 让主
    循环走正常 return 路径 (与 Ctrl+D / /exit 对齐),避免 SystemExit 冒到 asyncio
    顶层激活外层 cancel scope 撞 MCP anyio task-affinity。
    断言:run() 正常返回 + "bye" 输出 + _should_exit 标记为真。
    """
    source = scripted_input([KeyboardInterrupt(), KeyboardInterrupt()])
    repl, out = _make_repl(_FakeApp(), source=source)
    await repl.run()  # 不应抛 SystemExit
    assert "bye" in out.getvalue()
    assert repl._should_exit is True


async def test_repl_idle_double_ctrl_c_outside_window_does_not_exit() -> None:
    """空闲提示符两次 Ctrl+C 间隔超过窗口：仍只提示，不退出。"""
    repl, _ = _make_repl(_FakeApp())
    repl._handle_idle_interrupt()
    repl._last_interrupt_at = time.monotonic() - (
        repl_mod.DOUBLE_INTERRUPT_WINDOW_SEC + 0.5
    )
    repl._handle_idle_interrupt()  # 不应抛 SystemExit


async def test_repl_cancel_appends_synthetic_tool_result_for_unpaired_calls() -> None:
    """transcript 里有 2 个孤儿 ToolCall：
    应追加 2 条 [CANCELLED] ToolResult Parts，每个 tool_call_id 对得上。"""
    transcript = [
        UserText(content="hi"),
        AssistantText(content="thinking"),
        ToolCall(tool_call_id="call_1", tool_name="read_file", args={"path": "a.txt"}),
        ToolCall(tool_call_id="call_2", tool_name="list_dir", args={"path": "."}),
    ]
    fake_app = _StatefulFakeApp(initial_transcript=transcript)
    repl, _ = _make_repl(fake_app)

    repl._cancel_current_turn()

    assert len(fake_app.update_calls) == 1
    appended = fake_app.update_calls[0]["transcript"]
    assert len(appended) == 2
    ids = {p.tool_call_id for p in appended}
    assert ids == {"call_1", "call_2"}
    names = {p.tool_name for p in appended}
    assert names == {"read_file", "list_dir"}
    for p in appended:
        assert isinstance(p, ToolResult)
        assert p.status == "error"
        assert "[CANCELLED]" in p.content


async def test_repl_cancel_skips_already_paired_tool_calls() -> None:
    """transcript 有 2 个 ToolCall，其中 1 个已配对 ToolResult：
    只补另一个未配对的。"""
    transcript = [
        UserText(content="hi"),
        ToolCall(tool_call_id="call_1", tool_name="read_file", args={"path": "a.txt"}),
        ToolCall(tool_call_id="call_2", tool_name="list_dir", args={"path": "."}),
        ToolResult(
            tool_call_id="call_1",
            tool_name="read_file",
            content="ok",
            status="ok",
        ),
    ]
    fake_app = _StatefulFakeApp(initial_transcript=transcript)
    repl, _ = _make_repl(fake_app)

    repl._cancel_current_turn()

    assert len(fake_app.update_calls) == 1
    appended = fake_app.update_calls[0]["transcript"]
    assert len(appended) == 1
    assert appended[0].tool_call_id == "call_2"
    assert isinstance(appended[0], ToolResult)


async def test_repl_cancel_noop_when_no_orphan_tool_calls() -> None:
    """transcript 里没有孤儿 ToolCall：不调 update_state。"""
    fake_app = _StatefulFakeApp(initial_transcript=[UserText(content="hi")])
    repl, _ = _make_repl(fake_app)

    repl._cancel_current_turn()

    assert fake_app.update_calls == []


async def test_repl_cancel_noop_when_transcript_empty() -> None:
    """transcript 空：不调 update_state。"""
    fake_app = _StatefulFakeApp(initial_transcript=[])
    repl, _ = _make_repl(fake_app)

    repl._cancel_current_turn()

    assert fake_app.update_calls == []


async def test_request_cancel_cancels_both_token_and_task() -> None:
    """_request_cancel 同时 cancel token 和 task。"""
    import contextlib

    from agent_lg.runtime import CancellationToken

    repl, _ = _make_repl(_FakeApp())
    fake_token = CancellationToken()
    fake_task: asyncio.Task[None] = asyncio.create_task(asyncio.sleep(10))
    repl._current_token = fake_token
    repl._current_turn_task = fake_task
    try:
        repl._request_cancel()
        assert fake_token.cancelled is True
        # cancel 是请求；让事件循环跑一下让 task 实际进入 cancelled 态
        await asyncio.sleep(0)
        assert fake_task.cancelled() or fake_task.done()
    finally:
        if not fake_task.done():
            fake_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await fake_task


async def test_request_cancel_when_idle_is_noop() -> None:
    """空闲期(_current_token=None / _current_turn_task=None)不报错。"""
    repl, _ = _make_repl(_FakeApp())
    repl._current_token = None
    repl._current_turn_task = None
    repl._request_cancel()  # 不该抛


async def test_repl_creates_fresh_token_each_turn(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REPL 主循环每轮创建新 token，不复用上一轮的。"""
    source = scripted_input(["a", "b", "/exit"])
    calls = _install_fake_run_turn(monkeypatch)
    repl, _ = _make_repl(_FakeApp(), source=source)
    await repl.run()
    assert len(calls) == 2
    t0 = calls[0]["token"]
    t1 = calls[1]["token"]
    assert t0 is not None
    assert t1 is not None
    assert t0 is not t1


async def test_repl_clears_token_after_turn(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """一轮跑完后，repl._current_token 清成 None（与 _current_turn_task 同步）。"""
    source = scripted_input(["hi", "/exit"])
    _install_fake_run_turn(monkeypatch)
    repl, _ = _make_repl(_FakeApp(), source=source)
    await repl.run()
    assert repl._current_token is None
    assert repl._current_turn_task is None


async def test_cancel_event_triggers_request_cancel_during_turn(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模拟前端 set cancel_event：REPL 主循环监听到后调 _request_cancel。"""
    source = scripted_input(["q1", "/exit"])

    cancel_calls: list[int] = []

    async def fake_run_turn(prompt: str, token: Any = None) -> None:
        # 等被外部取消
        await asyncio.sleep(10)

    repl, out = _make_repl(_FakeApp(), source=source)
    monkeypatch.setattr(repl, "_run_turn", fake_run_turn)

    original_request_cancel = repl._request_cancel

    def tracked_request_cancel() -> None:
        cancel_calls.append(1)
        original_request_cancel()

    monkeypatch.setattr(repl, "_request_cancel", tracked_request_cancel)

    # 起一个 task 在 50ms 后 set cancel_event
    async def fire_cancel() -> None:
        await asyncio.sleep(0.05)
        source.cancel_event.set()

    asyncio.create_task(fire_cancel())
    await repl.run()

    assert cancel_calls, "cancel_event set 后应触发 _request_cancel"
    assert "任务已取消" in out.getvalue()


async def test_repl_run_does_not_auto_start_mcp_manager(
    scripted_input: Any,
) -> None:
    """Regression: Repl.run() no longer owns MCP start lifecycle — run_repl does.

    Ensures no double-start when run_repl starts manager before assemble and
    passes it to Repl. Repl.__init__ must not call start(), and Repl.run()
    must not call start() either.
    """
    from unittest.mock import AsyncMock

    fake_mgr = AsyncMock()
    source = scripted_input(["/exit"])

    out_buf = StringIO()
    console = Console(file=out_buf, force_terminal=False, no_color=True)
    repl = Repl(
        app=_FakeApp(),
        console=console,
        renderer_factory=lambda: _FakeRenderer(),
        source=source,
        mcp_manager=fake_mgr,
    )

    # After construction: start must not have been called yet.
    fake_mgr.start.assert_not_called()

    # After running (with immediate /exit): start still must not be called.
    await repl.run()
    fake_mgr.start.assert_not_called()


async def test_run_repl_starts_manager_before_assemble(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: run_repl() must call mcp_manager.start() before assemble_tools.

    Same root-cause as oneshot: McpSource.load() reads manager.list_tools()
    at call time, so manager must be connected first or the tool list is empty.
    """
    from types import SimpleNamespace as SN
    import asyncio as _asyncio

    from agent_lg.cli import repl as repl_mod_local

    calls: list[str] = []

    class FakeMgr:
        async def start(self, progress_cb=None) -> None:
            calls.append("start")

        async def stop(self) -> None:
            calls.append("stop")

    fake_mgr = FakeMgr()

    async def _fake_assemble(settings, blob_store=None, mcp_manager=None):
        calls.append("assemble")
        return ([], [], None)

    def _fake_create_chat_model():
        return object()

    def _fake_get_settings():
        return SN(
            react_soft_limit=50,
            react_extension_grants=3,
            react_extension_size=50,
            react_hard_ceiling=500,
            mcp_enabled=True,
            mcp_debug=False,
            log_dir=None,
            log_enabled=False,
            log_max_files=10,
            debug_force_tokenizer_estimate=False,
            token_estimate_calibration=1.0,
            compact_threshold_tokens=100_000,
            compact_failure_streak_max=3,
            tail_candidate_turns=10,
            compact_summary_max_chars=10_000,
            tool_output_max_chars_for_llm=4_000,
            protected_tools_for_llm=[],
            subagent_timeout_default_sec=300.0,
            archive_dir="",  # resume 路由需要;"" → 走 cwd/.agent-lg/archive 默认值
        )

    def _fake_build_react_graph(llm, tools, **kw):
        # Return a fake app stub that Repl can use without error
        return _FakeApp()

    def _fake_make_repl_serde():
        return None

    # StdinInputSource needs a running event loop; we'll patch it entirely
    class _FakeStdinSource:
        def __init__(self, **kw): ...
        cancel_event = _asyncio.Event()
        async def read_line(self) -> str: raise EOFError
        async def close(self) -> None: ...

    monkeypatch.setattr(repl_mod_local, "McpManager", lambda *a, **kw: fake_mgr)
    monkeypatch.setattr("agent_lg.runtime.assembly.assemble_tools", _fake_assemble)
    monkeypatch.setattr(repl_mod_local, "create_chat_model", _fake_create_chat_model)
    monkeypatch.setattr("agent_lg.runtime.assembly.build_react_graph", _fake_build_react_graph)
    monkeypatch.setattr(repl_mod_local, "StdinInputSource", _FakeStdinSource)
    monkeypatch.setattr(repl_mod_local, "load_dotenv", lambda: None)
    # Patch get_settings via the local import inside run_repl
    import agent_lg.config.settings as settings_mod
    monkeypatch.setattr(settings_mod, "get_settings", _fake_get_settings)
    import agent_lg.runtime.checkpoint as checkpoint_mod
    monkeypatch.setattr(checkpoint_mod, "make_repl_serde", _fake_make_repl_serde)

    import argparse
    args = argparse.Namespace(no_mcp=False, mcp_config=None, mcp_debug=False, debug=False)
    await repl_mod_local.run_repl(args)

    assert "start" in calls, f"manager.start() was never called: {calls}"
    assert "assemble" in calls, f"assemble_tools was never called: {calls}"
    assert "stop" in calls, f"manager.stop() was never called: {calls}"

    start_i = calls.index("start")
    assemble_i = calls.index("assemble")
    stop_i = calls.index("stop")
    assert start_i < assemble_i, (
        f"start() must precede assemble_tools(); got order: {calls}"
    )
    assert stop_i > assemble_i, (
        f"stop() must come after assemble_tools(); got order: {calls}"
    )


async def test_repl_clears_cancel_event_each_turn(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """每轮开始前 source.cancel_event.clear()，避免上一轮残留触发本轮取消。"""
    source = scripted_input(["a", "b", "/exit"])

    # 预先 set，让"上一轮残留"成立
    source.cancel_event.set()

    calls = _install_fake_run_turn(monkeypatch)
    repl, _ = _make_repl(_FakeApp(), source=source)
    await repl.run()

    assert len(calls) == 2
    # cancel_event 在每轮 run_turn 完成时已被 clear；最后一轮跑完应是清状态
    assert not source.cancel_event.is_set()


async def test_request_cancel_clears_cancel_event() -> None:
    """_request_cancel 必须清理 cancel_event —— 修 2026-07-08 手测发现的
    Ctrl+C 双击退出 bug 回归网。

    场景:任务期 signal handler set cancel_event 后,REPL 主循环外层
    asyncio.wait 消费 event 并调 _request_cancel 取消任务。若 _request_cancel
    不 clear event,回到空闲期后 stdin_source._handle_ctrl_c 的
    `if is_set(): return` 幂等哨会误吞下一次 Ctrl+C。
    """
    import contextlib

    from agent_lg.runtime import CancellationToken

    repl, _out = _make_repl(_FakeApp())
    # 模拟任务期状态:创建 token + task,signal handler 已 set event
    task = asyncio.create_task(asyncio.sleep(10))
    repl._current_token = CancellationToken()
    repl._current_turn_task = task
    repl.source.cancel_event.set()  # signal handler 上次 set 的

    # 调 _request_cancel(集中点)
    repl._request_cancel()

    # 核心断言:cancel_event 已被 clear(修 2026-07-08 前这会 fail)
    assert not repl.source.cancel_event.is_set(), (
        "_request_cancel 必须清理 cancel_event, 否则空闲期 Ctrl+C 幂等哨 "
        "会误吞后续按键"
    )
    # 附带断言:token / task 都被 cancel(_request_cancel 既有语义)
    assert repl._current_token.cancelled is True
    # cancel() 是请求；让事件循环跑一下让 task 真正进入 cancelled 态
    await asyncio.sleep(0)
    assert task.cancelled() or task.done()

    # 清理
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def test_cancel_then_double_ctrl_c_can_exit(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """任务期 signal set cancel_event → 取消任务 → 空闲期再触发 cancel_event
    应能被下一轮消费/翻译为 KeyboardInterrupt。

    这是修 2026-07-08 手测发现 bug 的集成测防护:若 _request_cancel 不 clear
    cancel_event, 主循环下一轮 read_line 前的 clear 虽然能修但发生太晚 ——
    实际生产里 pt binding 在 read_line 内部触发,幂等哨已经拦截。此测通过
    scripted_input 模拟 REPL 主循环,直接观察 cancel_event 在 _request_cancel
    后就该被清干净。
    """
    import asyncio as _asyncio

    # 编排:
    # - line 1: 一个 prompt,主循环创建 turn task 跑
    # - line 2: fake 让 turn task 里"永远跑"直到被 cancel
    # - 我们在 turn task 起来后手工 set cancel_event 模拟 signal handler
    source = scripted_input(["run task", "/exit"])
    app = _FakeApp()
    repl, _out = _make_repl(app, source=source)

    async def _hang_forever(prompt: str, token: Any = None) -> None:
        # 让 turn task 卡住直到被 cancel
        try:
            await _asyncio.sleep(999)
        except _asyncio.CancelledError:
            raise

    monkeypatch.setattr(repl, "_run_turn", _hang_forever)

    # 让主循环启动
    run_task = _asyncio.create_task(repl.run())
    # 等主循环进入 wait(turn_task, cancel_waiter)
    await _asyncio.sleep(0.05)

    # 断言:主循环正在 wait
    assert repl._current_turn_task is not None
    assert not repl._current_turn_task.done()

    # 模拟"任务期 signal handler set cancel_event"
    source.cancel_event.set()

    # 等主循环 asyncio.wait 消费 event,调 _request_cancel,取消 turn
    await _asyncio.sleep(0.1)

    # 断言:_request_cancel 后 cancel_event 已 clear(bug 修复的核心)
    assert not source.cancel_event.is_set(), (
        "任务期 cancel 完成后 cancel_event 应清干净, "
        "否则空闲期 Ctrl+C 幂等哨会误吞下一次按键"
    )
    # turn 已被 cancel
    assert repl._current_turn_task is None or repl._current_turn_task.done()

    # 主循环继续,读取 "/exit" 干净退出
    await _asyncio.wait_for(run_task, timeout=2.0)


# ===== Repl.resume_from 参数单测 =====
# 只测装配阶段的属性挂载 / lock_stack 生命周期;真跑 REPL 走集成测。


def _make_loaded(thread_id: str = "abc" + "0" * 29) -> LoadedSession:
    """构造 fake LoadedSession(带真 ExitStack 但空 context)。"""
    now = datetime.now(timezone.utc)
    stack = ExitStack()  # 空 stack,close 无副作用
    return LoadedSession(
        thread_id=thread_id,
        parts=[],
        index_entry=SessionIndexEntry(
            thread_id=thread_id,
            created_at=now,
            updated_at=now,
            title="test",
            part_count=0,
            last_part_id="",
        ),
        lock_stack=stack,
    )


def test_repl_resume_from_sets_thread_id(minimal_repl_kwargs: dict) -> None:
    """resume_from 非 None → repl.thread_id 走 LoadedSession.thread_id。"""
    from agent_lg.cli.repl import Repl

    loaded = _make_loaded("abc" + "0" * 29)
    repl = Repl(**minimal_repl_kwargs, resume_from=loaded)
    assert repl.thread_id == "abc" + "0" * 29
    assert repl._resume_pending is loaded
    assert repl._resume_lock_stack is loaded.lock_stack


def test_repl_no_resume_uses_random_uuid(minimal_repl_kwargs: dict) -> None:
    """resume_from is None → thread_id 生成新 uuid(32 hex)。"""
    from agent_lg.cli.repl import Repl

    repl = Repl(**minimal_repl_kwargs)
    assert len(repl.thread_id) == 32
    assert repl._resume_pending is None
    assert repl._resume_lock_stack is None


async def test_run_repl_archive_disabled_skips_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 3: archive_enabled=False + resume flag → resume_loaded stays None,
    no archive I/O, warning printed, REPL starts as new session.
    """
    from types import SimpleNamespace as SN
    import asyncio as _asyncio

    from agent_lg.cli import repl as repl_mod_local

    calls: list[str] = []

    class FakeMgr:
        async def start(self, progress_cb=None) -> None:
            calls.append("start")

        async def stop(self) -> None:
            calls.append("stop")

    async def _fake_assemble(settings, blob_store=None, mcp_manager=None):
        calls.append("assemble")
        return ([], [], None)

    def _fake_create_chat_model():
        return object()

    def _fake_get_settings():
        return SN(
            react_soft_limit=50,
            react_extension_grants=3,
            react_extension_size=50,
            react_hard_ceiling=500,
            mcp_enabled=False,  # disable mcp to simplify test
            mcp_debug=False,
            log_dir=None,
            log_enabled=False,
            log_max_files=10,
            debug_force_tokenizer_estimate=False,
            token_estimate_calibration=1.0,
            compact_threshold_tokens=100_000,
            compact_failure_streak_max=3,
            tail_candidate_turns=10,
            compact_summary_max_chars=10_000,
            tool_output_max_chars_for_llm=4_000,
            protected_tools_for_llm=[],
            subagent_timeout_default_sec=300.0,
            archive_dir="",
            archive_enabled=False,  # ← Finding 3: archive disabled
        )

    def _fake_build_react_graph(llm, tools, **kw):
        return _FakeApp()

    def _fake_make_repl_serde():
        return None

    class _FakeStdinSource:
        def __init__(self, **kw): ...
        cancel_event = _asyncio.Event()
        async def read_line(self) -> str: raise EOFError
        async def close(self) -> None: ...

    resolve_by_picker_calls: list[str] = []

    monkeypatch.setattr("agent_lg.runtime.assembly.assemble_tools", _fake_assemble)
    monkeypatch.setattr(repl_mod_local, "create_chat_model", _fake_create_chat_model)
    monkeypatch.setattr("agent_lg.runtime.assembly.build_react_graph", _fake_build_react_graph)
    monkeypatch.setattr(repl_mod_local, "StdinInputSource", _FakeStdinSource)
    monkeypatch.setattr(repl_mod_local, "load_dotenv", lambda: None)
    import agent_lg.config.settings as settings_mod
    monkeypatch.setattr(settings_mod, "get_settings", _fake_get_settings)
    import agent_lg.runtime.checkpoint as checkpoint_mod
    monkeypatch.setattr(checkpoint_mod, "make_repl_serde", _fake_make_repl_serde)
    # Spy via list_sessions (called inside resolve_by_picker when it's not skipped).
    # If archive_enabled guard works, list_sessions must NOT be called.
    import agent_lg.archive.reader as reader_mod
    monkeypatch.setattr(reader_mod, "list_sessions", lambda *a, **kw: resolve_by_picker_calls.append("list_sessions") or [])

    import argparse
    args = argparse.Namespace(
        no_mcp=True,
        mcp_config=None,
        mcp_debug=False,
        debug=False,
        resume="",          # ← user gave --resume flag
        continue_last=False,
    )

    await repl_mod_local.run_repl(args)

    # list_sessions must NOT have been called (archive I/O skipped entirely)
    assert resolve_by_picker_calls == [], (
        "list_sessions must not be called when archive_enabled=False"
    )
