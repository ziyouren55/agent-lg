"""StdinInputSource 测试 —— sigint guard 行为 + cancel_event 触发链。

策略：sigint guard 单元测试用真实 SIGINT；StdinInputSource 自身测构造/close。
"""

from __future__ import annotations

import asyncio
import os
import signal
import warnings
from typing import Any

import pytest

from agent_lg.cli.stdin_source import (
    StdinInputSource,
    _install_sigint_guard,
    _install_sigint_guard_unix,
    _install_sigint_guard_windows_stub,
)


def test_install_sigint_guard_windows_stub_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows stub：打 RuntimeWarning，返回 no-op (reinstall, cleanup)。"""
    monkeypatch.setattr("sys.platform", "win32")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reinstall, cleanup = _install_sigint_guard(
            loop=None,
            cancel_event=asyncio.Event(),
            has_current_turn=lambda: False,
        )

    assert any(
        issubclass(w.category, RuntimeWarning) and "REPL" in str(w.message)
        for w in caught
    ), f"expected RuntimeWarning about REPL, got: {[str(w.message) for w in caught]}"
    reinstall()
    cleanup()


async def test_sigint_during_turn_sets_cancel_event() -> None:
    """sigint guard 在 has_current_turn=True 时把 cancel_event set 上。

    与 cancellation 路径对接：REPL 主循环 await cancel_event 后调 _request_cancel。
    """
    loop = asyncio.get_running_loop()
    cancel_event = asyncio.Event()
    has_turn = True

    reinstall, cleanup = _install_sigint_guard_unix(
        loop=loop,
        cancel_event=cancel_event,
        has_current_turn=lambda: has_turn,
    )
    try:
        os.kill(os.getpid(), signal.SIGINT)
        await asyncio.sleep(0.05)
        assert cancel_event.is_set()
    finally:
        cleanup()


async def test_sigint_when_idle_does_not_set_cancel_event() -> None:
    """空闲态（has_current_turn=False）SIGINT 不动 cancel_event，走默认 KI 路径。

    用 try/except 接住默认 KI（default_int_handler 抛 KeyboardInterrupt）。
    """
    loop = asyncio.get_running_loop()
    cancel_event = asyncio.Event()

    reinstall, cleanup = _install_sigint_guard_unix(
        loop=loop,
        cancel_event=cancel_event,
        has_current_turn=lambda: False,
    )
    try:
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGINT)
            await asyncio.sleep(0.05)
        assert not cancel_event.is_set()
    finally:
        cleanup()


async def test_stdin_source_construct_and_close() -> None:
    """构造 source 装 sigint guard，close 还原。

    不真发 SIGINT，只验生命周期：构造不抛、close 不抛。
    """
    loop = asyncio.get_running_loop()
    src = StdinInputSource(loop=loop, has_current_turn=lambda: False)
    assert isinstance(src.cancel_event, asyncio.Event)
    await src.close()


async def test_stdin_source_read_line_translates_cancellederror_to_ki(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prompt_async 内部 CancelledError 翻译成 KeyboardInterrupt。

    与原 _read_line 行为一致——上层 REPL 只接 KI/EOFError。
    """
    loop = asyncio.get_running_loop()
    src = StdinInputSource(loop=loop, has_current_turn=lambda: False)

    async def fake_prompt_async(self: Any, *a: Any, **kw: Any) -> Any:
        raise asyncio.CancelledError

    monkeypatch.setattr(
        "prompt_toolkit.PromptSession.prompt_async",
        fake_prompt_async,
    )

    try:
        with pytest.raises(KeyboardInterrupt):
            await src.read_line()
    finally:
        await src.close()
