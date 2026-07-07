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
# read_line + pt key binding 覆盖(方式 E, 2026-07-08)
# ─────────────────────────────────────────────────────────────────


async def test_read_line_returns_line_normally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prompt_async 返回 str → read_line 返回该 str。"""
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
    finally:
        await src.close()


async def test_read_line_pt_returns_none_translates_to_ki_and_clears_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """空闲期 Ctrl+C:pt key binding 内 set event + app.exit() → prompt_async
    返回 None → read_line 抛 KI + 消费 event。
    """
    loop = asyncio.get_running_loop()
    src = StdinInputSource(loop=loop)

    async def fake_prompt_async(self: object, *_a: object, **_kw: object) -> None:
        # 仿真 key binding 已经 set 过 event 并调 app.exit(),
        # pt 收尾后 prompt_async 干净返回 None。
        src.cancel_event.set()
        return None

    monkeypatch.setattr(
        "prompt_toolkit.PromptSession.prompt_async",
        fake_prompt_async,
    )

    try:
        with pytest.raises(KeyboardInterrupt):
            await src.read_line()
        # 谁消费谁 clear —— read_line 应已 clear
        assert not src.cancel_event.is_set(), (
            "read_line 消费空闲期 cancel_event 后应 clear"
        )
    finally:
        await src.close()


async def test_read_line_eof_raises_eoferror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prompt_async 抛 EOFError → read_line 冒出(不翻译为 KI)。"""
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


async def test_stdin_source_installs_ctrl_c_key_binding() -> None:
    """构造 StdinInputSource 后,PromptSession 应有 c-c 自定义 binding。

    这是方式 E 的核心装配点 —— 若 binding 未装,空闲期 Ctrl+C 会走 pt 默认
    行为(抛 KI),方式 E 通路失效。用结构检查作为回归网。
    """
    loop = asyncio.get_running_loop()
    src = StdinInputSource(loop=loop)
    try:
        bindings = src._session.key_bindings
        assert bindings is not None, "PromptSession 应装了自定义 key_bindings"
        # bindings 是 KeyBindings/MergedKeyBindings/... 具体类型看 pt 版本;
        # 用 get_bindings_for_keys 语义化查而非依赖内部结构
        from prompt_toolkit.keys import Keys
        # pt 里 c-c 用 Keys.ControlC 表示;get_bindings_for_keys 期望 tuple
        matches = bindings.get_bindings_for_keys((Keys.ControlC,))
        assert matches, "应至少有 1 条 c-c 绑定"
    finally:
        await src.close()
