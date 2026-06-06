"""集成测试:wrap_tools 后,同步实现的工具能在 cancel 后 500ms 内退出。

立项动机的活体验证:read_file 是同步实现(Path.read_text),没有 await 边界,
原生 asyncio CancelledError 注入对它无效。wrap_tool 在入口加
current_token().raise_if_cancelled() 后,cancel 必须能让它提前退出。

设计见 mydocs/specs/2026-06-05-tool-registry-and-wrap-design.md §节 2,5。
"""
from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from agent_lg.runtime.cancellation import (
    CancellationToken,
    _SENTINEL,
    _set_current_token,
)
from agent_lg.tools import read_file
from agent_lg.tools.wrap import wrap_tool


@pytest.mark.asyncio
async def test_sync_tool_exits_within_500ms_after_cancel() -> None:
    target = Path("__cancel_probe.txt")
    target.write_text("probe", encoding="utf-8")
    try:
        wrapped = wrap_tool(read_file, timeout=30.0)
        token = CancellationToken()
        _set_current_token(token)
        try:
            token.cancel()
            t0 = time.monotonic()
            with pytest.raises(asyncio.CancelledError):
                await wrapped.ainvoke({"path": str(target)})
            elapsed = time.monotonic() - t0
            assert elapsed < 0.5, (
                f"wrapped sync tool took {elapsed:.3f}s to exit after cancel, "
                f"expected < 0.5s"
            )
        finally:
            _set_current_token(_SENTINEL)
    finally:
        target.unlink(missing_ok=True)
