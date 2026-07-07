"""StdinInputSource 测试 —— sigint guard 行为 + cancel_event 触发链。

策略：sigint guard 单元测试用真实 SIGINT；StdinInputSource 自身测构造/close。
"""

from __future__ import annotations

import asyncio
import os
import signal
import warnings

import pytest

from agent_lg.cli.stdin_source import (
    StdinInputSource,
    _install_sigint_guard,
    _install_sigint_guard_unix,
)


def test_install_sigint_guard_windows_stub_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows stub：打 RuntimeWarning，返回 no-op (reinstall, cleanup)。"""
    monkeypatch.setattr("sys.platform", "win32")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reinstall, cleanup = _install_sigint_guard(
            loop=None,
            cancel_event=asyncio.Event(),
        )

    assert any(
        issubclass(w.category, RuntimeWarning) and "REPL" in str(w.message)
        for w in caught
    ), f"expected RuntimeWarning about REPL, got: {[str(w.message) for w in caught]}"
    reinstall()
    cleanup()


async def test_sigint_during_turn_sets_cancel_event() -> None:
    """任务期 SIGINT 走 cancel_event(handler 去分支后此路径与空闲期合并)。

    与 test_sigint_when_idle_sets_cancel_event 语义等价,保留是为了
    覆盖"handler 里就是不该抛 KI 到 prompt_async"的历史回归防护。
    """
    loop = asyncio.get_running_loop()
    cancel_event = asyncio.Event()

    reinstall, cleanup = _install_sigint_guard_unix(
        loop=loop,
        cancel_event=cancel_event,
    )
    try:
        os.kill(os.getpid(), signal.SIGINT)
        await asyncio.sleep(0.05)
        assert cancel_event.is_set()
    finally:
        cleanup()


async def test_sigint_when_idle_sets_cancel_event() -> None:
    """空闲态 SIGINT 也 set cancel_event(方案三:handler 去分支,单入口)。

    历史:前身 spec 里 handler 空闲期走 default_int_handler 抛 KI,
    同时让 Python 3.11+ 的 asyncio event loop 给 main task 打 cancel
    标记,撞 anyio scope task 亲和性。方案三改成 handler 无条件
    cancel_event.set —— 谁在等就是谁的事(read_line 双等 / REPL 主循环)。
    """
    loop = asyncio.get_running_loop()
    cancel_event = asyncio.Event()

    reinstall, cleanup = _install_sigint_guard_unix(
        loop=loop,
        cancel_event=cancel_event,
    )
    try:
        os.kill(os.getpid(), signal.SIGINT)
        await asyncio.sleep(0.05)
        assert cancel_event.is_set(), "空闲期 SIGINT 必须 set cancel_event"
    finally:
        cleanup()


async def test_stdin_source_construct_and_close() -> None:
    """构造 source 装 sigint guard,close 还原(方案三签名简化后不再收 has_current_turn)。"""
    loop = asyncio.get_running_loop()
    src = StdinInputSource(loop=loop)   # ← 去掉 has_current_turn=lambda: False
    assert isinstance(src.cancel_event, asyncio.Event)
    await src.close()


# ─────────────────────────────────────────────────────────────────
# read_line 双等分支覆盖(方案三)
# ─────────────────────────────────────────────────────────────────


async def test_read_line_cancel_event_translates_to_ki(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cancel_event 先到 → read_line 抛 KeyboardInterrupt + 消费 event 后 clear。

    仿真:pt prompt_async 挂起(等一个永不到的 Event),外部 set cancel_event。
    """
    loop = asyncio.get_running_loop()
    src = StdinInputSource(loop=loop)

    # pt prompt_async 用一个永挂的 Event 模拟
    pending = asyncio.Event()

    async def fake_prompt_async(self: object, *_a: object, **_kw: object) -> str:
        await pending.wait()   # 永远不会 set,除非外部 cancel prompt_task
        return "unreached"

    # app.exit 用可观测的 mock;不真调 pt 内部
    exit_called: list[bool] = [False]

    def fake_app_exit(self: object) -> None:
        exit_called[0] = True

    monkeypatch.setattr(
        "prompt_toolkit.PromptSession.prompt_async",
        fake_prompt_async,
    )
    monkeypatch.setattr(
        "prompt_toolkit.application.application.Application.exit",
        fake_app_exit,
    )

    async def trigger_cancel() -> None:
        await asyncio.sleep(0.02)   # 让 read_line 先进 asyncio.wait
        src.cancel_event.set()

    try:
        # asyncio.gather 不能用于捕获协程内部 raise KeyboardInterrupt ——
        # KI 是 BaseException,task 里抛出会直接杀 event loop。
        # 正确做法:trigger 作后台 task,直接 await read_line() 让 pytest.raises 捕获。
        trigger_task = asyncio.create_task(trigger_cancel())
        with pytest.raises(KeyboardInterrupt):
            await src.read_line()
        await trigger_task
        # 谁消费谁 clear —— read_line 应已 clear
        assert not src.cancel_event.is_set(), (
            "read_line 消费 cancel_event 后应 clear"
        )
        # pt 公开退出 API 应被调
        assert exit_called[0], "app.exit() 应被调用以干净还原终端"
    finally:
        await src.close()


async def test_read_line_prompt_completes_normally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prompt_async 正常返回字符串 → read_line 返回该字符串;cancel_task 清理无残留。"""
    loop = asyncio.get_running_loop()
    src = StdinInputSource(loop=loop)

    async def fake_prompt_async(self: object, *_a: object, **_kw: object) -> str:
        return "hello"

    monkeypatch.setattr(
        "prompt_toolkit.PromptSession.prompt_async",
        fake_prompt_async,
    )

    try:
        line = await src.read_line()
        assert line == "hello"
        # 确认没有 pending task 残留(cancel_task 应已被 cancel + await 完)
        pending = [
            t for t in asyncio.all_tasks(loop)
            if t.get_name() == "stdin-cancel-waiter" and not t.done()
        ]
        assert not pending, f"cancel_task 未清理: {pending}"
    finally:
        await src.close()


async def test_read_line_eof_still_raises_eoferror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prompt_async 抛 EOFError → read_line 抛 EOFError(不误翻译为 KI)。"""
    loop = asyncio.get_running_loop()
    src = StdinInputSource(loop=loop)

    async def fake_prompt_async(self: object, *_a: object, **_kw: object) -> str:
        raise EOFError()

    monkeypatch.setattr(
        "prompt_toolkit.PromptSession.prompt_async",
        fake_prompt_async,
    )

    try:
        with pytest.raises(EOFError):
            await src.read_line()
    finally:
        await src.close()


async def test_read_line_app_exit_failure_falls_back_to_task_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """app.exit() 抛异常 → read_line 仍抛 KI(通过 prompt_task.cancel 兜底)。"""
    loop = asyncio.get_running_loop()
    src = StdinInputSource(loop=loop)

    pending = asyncio.Event()

    async def fake_prompt_async(self: object, *_a: object, **_kw: object) -> str:
        try:
            await pending.wait()   # 挂着,等 task.cancel 打断
            return "unreached"
        except asyncio.CancelledError:
            raise   # 让 cancel 干净冒出去

    def fake_app_exit_raises(self: object) -> None:
        raise RuntimeError("pt app not running")

    monkeypatch.setattr(
        "prompt_toolkit.PromptSession.prompt_async",
        fake_prompt_async,
    )
    monkeypatch.setattr(
        "prompt_toolkit.application.application.Application.exit",
        fake_app_exit_raises,
    )

    async def trigger_cancel() -> None:
        await asyncio.sleep(0.02)
        src.cancel_event.set()

    try:
        # 同 test_read_line_cancel_event_translates_to_ki:
        # trigger 作后台 task,直接 await read_line() 让 pytest.raises 捕获 KI。
        trigger_task = asyncio.create_task(trigger_cancel())
        with pytest.raises(KeyboardInterrupt):
            await src.read_line()
        await trigger_task
    finally:
        await src.close()
