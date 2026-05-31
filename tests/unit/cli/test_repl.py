# tests/unit/cli/test_repl.py
"""REPL 行为测试。

策略：用 _FakeApp + _FakeRenderer 替代真 graph 与渲染器；用一个 _ScriptedInputs
fixture 把 PromptSession.prompt_async 替换成"按预设序列吐 lines"。
不测 Rich 字符级渲染。
"""

from __future__ import annotations

import time
from io import StringIO
from typing import Any, AsyncIterator

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from rich.console import Console

from agent_lg.cli.repl import Repl
from agent_lg.errors import ConfigError
from agent_lg.cli import repl as repl_mod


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
        return type("S", (), {"values": {"messages": []}})()

    def update_state(self, config: dict, values: dict) -> None:
        return None

    def astream_events(self, *args: Any, **kwargs: Any) -> AsyncIterator[dict]:
        raise AssertionError(
            "_FakeApp.astream_events 不应再被调到——REPL 现在走 runtime.run_turn"
        )


class _StatefulFakeApp:
    """带 get_state / update_state 的 fake app，模拟 LangGraph 状态。

    state.values["messages"] 是 list[BaseMessage]。
    update_state 用 add_messages 的追加语义（这里直接 list extend）。
    """

    def __init__(self, initial_messages: list) -> None:
        self._messages = list(initial_messages)
        self.update_calls: list[dict] = []

    def get_state(self, config: dict) -> Any:
        snap = type("S", (), {})()
        snap.values = {"messages": list(self._messages)}
        return snap

    def update_state(self, config: dict, values: dict) -> None:
        self.update_calls.append(values)
        new_msgs = values.get("messages", [])
        self._messages.extend(new_msgs)


def _make_repl(app: _FakeApp, renderer_factory: Any | None = None) -> tuple[Repl, StringIO]:
    out = StringIO()
    console = Console(file=out, force_terminal=False, no_color=True)
    factory = renderer_factory or (lambda: _FakeRenderer())
    return Repl(app=app, console=console, renderer_factory=factory), out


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
def scripted_input(monkeypatch: pytest.MonkeyPatch):
    """把 PromptSession.prompt_async 替换成按预设序列吐 lines。
    用法：scripted_input(["line1", "line2", EOFError()])

    注意：patch 的是 PromptSession.prompt_async 这个 unbound method。
    fake 函数签名带 self，因为 prompt_async 是实例方法。
    """

    def install(seq: list[Any]) -> None:
        it = iter(seq)

        async def fake_prompt_async(self: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                v = next(it)
            except StopIteration as e:
                raise EOFError() from e
            if isinstance(v, BaseException):
                raise v
            return v

        monkeypatch.setattr(
            "prompt_toolkit.PromptSession.prompt_async",
            fake_prompt_async,
        )

    return install


async def test_repl_exits_on_slash_exit(scripted_input: Any) -> None:
    scripted_input(["/exit"])
    repl, _ = _make_repl(_FakeApp())
    await repl.run()  # 应正常返回，不抛


async def test_repl_exits_on_eof(scripted_input: Any) -> None:
    scripted_input([EOFError()])
    repl, out = _make_repl(_FakeApp())
    await repl.run()
    assert "bye" in out.getvalue()


async def test_repl_skips_blank_lines(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted_input(["", "   ", "/exit"])
    calls = _install_fake_run_turn(monkeypatch)
    repl, _ = _make_repl(_FakeApp())
    await repl.run()
    assert calls == []  # 空行不触发 run_turn


async def test_repl_runs_normal_turn(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted_input(["hello agent", "/exit"])
    calls = _install_fake_run_turn(monkeypatch)
    fake_renderer = _FakeRenderer()
    repl, _ = _make_repl(_FakeApp(), renderer_factory=lambda: fake_renderer)
    await repl.run()
    assert len(calls) == 1
    assert calls[0]["user_input"] == "hello agent"
    assert fake_renderer.calls == 1


async def test_repl_clear_starts_new_thread_id(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted_input(["hi", "/clear", "hi again", "/exit"])
    calls = _install_fake_run_turn(monkeypatch)
    repl, _ = _make_repl(_FakeApp())
    await repl.run()
    assert len(calls) == 2
    assert calls[0]["thread_id"] != calls[1]["thread_id"]
    assert calls[0]["thread_id"] is not None
    assert calls[1]["thread_id"] is not None


async def test_repl_clear_creates_new_renderer_instance(scripted_input: Any) -> None:
    scripted_input(["/clear", "/exit"])
    app = _FakeApp()
    instances: list[_FakeRenderer] = []

    def factory() -> _FakeRenderer:
        r = _FakeRenderer()
        instances.append(r)
        return r

    repl, _ = _make_repl(app, renderer_factory=factory)
    await repl.run()
    # 1 个初始 + 1 个 /clear 后
    assert len(instances) == 2
    assert instances[0] is not instances[1]


async def test_repl_handles_agent_error_with_friendly_panel(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scripted_input(["hi", "/exit"])
    _install_fake_run_turn(
        monkeypatch,
        raise_per_call=[ConfigError("env missing")],
    )
    repl, out = _make_repl(_FakeApp())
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

    scripted_input(["q1", "/exit"])
    app = _FakeApp()
    repl, out = _make_repl(app)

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
    scripted_input([KeyboardInterrupt(), "/exit"])
    repl, out = _make_repl(_FakeApp())
    await repl.run()  # 不应抛 SystemExit
    text = out.getvalue()
    assert "再按一次" in text


async def test_repl_idle_double_ctrl_c_within_window_exits(
    scripted_input: Any,
) -> None:
    """空闲提示符 1 秒内连按两次 Ctrl+C：退出。"""
    scripted_input([KeyboardInterrupt(), KeyboardInterrupt()])
    repl, out = _make_repl(_FakeApp())
    with pytest.raises(SystemExit):
        await repl.run()
    assert "bye" in out.getvalue()


async def test_repl_idle_double_ctrl_c_outside_window_does_not_exit() -> None:
    """空闲提示符两次 Ctrl+C 间隔超过窗口：仍只提示，不退出。"""
    from agent_lg.cli import repl as repl_mod

    repl, _ = _make_repl(_FakeApp())
    repl._handle_idle_interrupt()
    repl._last_interrupt_at = time.monotonic() - (
        repl_mod.DOUBLE_INTERRUPT_WINDOW_SEC + 0.5
    )
    repl._handle_idle_interrupt()  # 不应抛 SystemExit


async def test_repl_cancel_appends_synthetic_tool_message_for_unpaired_calls() -> None:
    """last AIMessage 有 2 个 tool_call、0 个 ToolMessage 配对：
    应追加 2 条 [CANCELLED] ToolMessage，每个 tool_call_id 对得上。"""
    ai = AIMessage(
        content="",
        tool_calls=[
            {"id": "call_1", "name": "read_file", "args": {"path": "a.txt"}},
            {"id": "call_2", "name": "list_dir", "args": {"path": "."}},
        ],
    )
    fake_app = _StatefulFakeApp(initial_messages=[ai])
    repl, _ = _make_repl(fake_app)

    repl._cancel_current_turn()

    assert len(fake_app.update_calls) == 1
    appended = fake_app.update_calls[0]["messages"]
    assert len(appended) == 2
    ids = {m.tool_call_id for m in appended}
    assert ids == {"call_1", "call_2"}
    for m in appended:
        assert isinstance(m, ToolMessage)
        assert "[CANCELLED]" in m.content


async def test_repl_cancel_skips_already_paired_tool_calls() -> None:
    """last AIMessage 有 2 个 tool_call，其中 1 个已配对 ToolMessage：
    只补另一个未配对的。"""
    ai = AIMessage(
        content="",
        tool_calls=[
            {"id": "call_1", "name": "read_file", "args": {"path": "a.txt"}},
            {"id": "call_2", "name": "list_dir", "args": {"path": "."}},
        ],
    )
    paired = ToolMessage(content="ok", tool_call_id="call_1")
    fake_app = _StatefulFakeApp(initial_messages=[ai, paired])
    repl, _ = _make_repl(fake_app)

    repl._cancel_current_turn()

    assert len(fake_app.update_calls) == 1
    appended = fake_app.update_calls[0]["messages"]
    assert len(appended) == 1
    assert appended[0].tool_call_id == "call_2"


async def test_repl_cancel_noop_when_last_is_not_ai_with_tool_calls() -> None:
    """last 是 HumanMessage 或没 tool_calls 的 AIMessage：不调 update_state。"""
    fake_app = _StatefulFakeApp(initial_messages=[HumanMessage(content="hi")])
    repl, _ = _make_repl(fake_app)

    repl._cancel_current_turn()

    assert fake_app.update_calls == []


def test_install_sigint_guard_windows_stub_warns(monkeypatch):
    """Windows 平台走 stub，打 RuntimeWarning 且返回 no-op (reinstall, cleanup)。"""
    import warnings
    from agent_lg.cli.repl import _install_sigint_guard

    monkeypatch.setattr("sys.platform", "win32")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reinstall, cleanup = _install_sigint_guard(
            loop=None,  # stub 不用
            request_cancel=lambda: None,
            has_current_turn=lambda: False,
        )

    assert any(
        issubclass(w.category, RuntimeWarning) and "REPL" in str(w.message)
        for w in caught
    ), f"expected RuntimeWarning about REPL, got: {[str(w.message) for w in caught]}"

    # 调用应不抛
    reinstall()
    cleanup()


async def test_repl_run_installs_and_cleans_up_sigint_guard(
    monkeypatch: pytest.MonkeyPatch, scripted_input: Any,
) -> None:
    """Repl.run() 应装哨兵、退出时 cleanup。

    模拟 /exit 路径——读到 "/exit" 后正常返回，cleanup 必被调一次。
    """
    from agent_lg.cli import repl as repl_module

    install_calls: list[str] = []
    reinstall_calls: list[str] = []
    cleanup_calls: list[str] = []

    def fake_install(loop: Any, request_cancel: Any, has_current_turn: Any) -> Any:
        install_calls.append("called")

        def reinstall() -> None:
            reinstall_calls.append("called")

        def cleanup() -> None:
            cleanup_calls.append("called")

        return reinstall, cleanup

    monkeypatch.setattr(repl_module, "_install_sigint_guard", fake_install)
    scripted_input(["/exit"])

    repl, _ = _make_repl(_FakeApp())
    await repl.run()

    assert install_calls == ["called"], "guard should be installed exactly once"
    assert cleanup_calls == ["called"], "cleanup should run on normal exit"


async def test_repl_run_reinstalls_after_each_prompt(
    monkeypatch: pytest.MonkeyPatch, scripted_input: Any,
) -> None:
    """每次 prompt_async 退出（含 KeyboardInterrupt 与正常返回）后都应 reinstall。

    脚本：先一次 KeyboardInterrupt（空闲 Ctrl+C，会被 _handle_idle_interrupt 消化），
    再 "/exit" 正常返回。两次 prompt 退出 → 两次 reinstall。
    """
    from agent_lg.cli import repl as repl_module

    reinstall_calls: list[str] = []

    def fake_install(loop: Any, request_cancel: Any, has_current_turn: Any) -> Any:
        def reinstall() -> None:
            reinstall_calls.append("called")

        def cleanup() -> None:
            pass

        return reinstall, cleanup

    monkeypatch.setattr(repl_module, "_install_sigint_guard", fake_install)
    scripted_input([KeyboardInterrupt(), "/exit"])

    repl, _ = _make_repl(_FakeApp())
    await repl.run()

    assert len(reinstall_calls) == 2, (
        f"expected 2 reinstalls (after idle KI + after /exit prompt), "
        f"got {len(reinstall_calls)}"
    )


async def test_request_cancel_cancels_both_token_and_task() -> None:
    """_request_cancel 同时 cancel token 和 task。"""
    import asyncio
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
    scripted_input(["a", "b", "/exit"])
    calls = _install_fake_run_turn(monkeypatch)
    repl, _ = _make_repl(_FakeApp())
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
    scripted_input(["hi", "/exit"])
    _install_fake_run_turn(monkeypatch)
    repl, _ = _make_repl(_FakeApp())
    await repl.run()
    assert repl._current_token is None
    assert repl._current_turn_task is None


async def test_sigint_during_turn_calls_request_cancel(
    scripted_input: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模拟 SIGINT handler 路径：sigint guard 收到信号 → 调 request_cancel。

    这里不真发信号，而是验证 _install_sigint_guard_unix 装出的 handler
    在 has_current_turn=True 时，会经事件循环调到 _request_cancel。

    依赖：_install_sigint_guard_unix 改成接 (loop, request_cancel,
    has_current_turn) 三参数。
    """
    import asyncio

    from agent_lg.cli.repl import _install_sigint_guard_unix

    loop = asyncio.get_running_loop()
    cancel_calls: list[int] = []

    def request_cancel() -> None:
        cancel_calls.append(1)

    has_turn = True

    reinstall, cleanup = _install_sigint_guard_unix(
        loop,
        request_cancel=request_cancel,
        has_current_turn=lambda: has_turn,
    )
    try:
        # 模拟 signal.signal 已装好，直接调 handler 路径——
        # 但 handler 是闭包内函数，没有公开访问。改用真实信号路径：
        # 通过 os.kill 给自己进程发 SIGINT，让 handler 触发。
        import os
        import signal as _signal

        os.kill(os.getpid(), _signal.SIGINT)
        # 给事件循环一拍把 call_soon_threadsafe 排到的回调跑了
        await asyncio.sleep(0.05)
        assert cancel_calls == [1]
    finally:
        cleanup()
