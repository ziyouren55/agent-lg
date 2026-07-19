"""Task 5 集成测试：wrap_tool 审批关口接入验证。

覆盖四条路径：
1. allow 工具（read_file，默认档 allow）→ wrap 后调用正常返回，不挂起。
2. ask 工具被 deny（run_shell + 后台 responder resolve deny）→ 抛 ToolError。
3. ask 工具被 allow once（run_shell + responder resolve allow）→ 正常执行返回。
4. 取消：审批挂起时 cancel 该 task → CancelledError 穿透 + _pending 被清空。

红线遵守：
- 不 mock check_permission / gate / wrap / evaluate 本身。
- fake 只出现在"人类应答"这一层：直接 get_pending().resolve(...) 填值。
- 用真实工具名（read_file / run_shell）命中真实默认档，不绕道。
"""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import pytest

from agent_lg.errors import ToolError
from agent_lg.permissions.context import set_permission_context
from agent_lg.permissions.models import ApprovalReply
from agent_lg.permissions.pending import get_pending
from agent_lg.tools.filesystem import read_file
from agent_lg.tools.shell import run_shell
from agent_lg.tools.wrap import wrap_tool


# ---------------------------------------------------------------------------
# 辅助：每个测试后清 PendingApprovals 单例，防跨测试污染
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _clean_pending() -> None:
    """每个测试前清空 pending 注册表，避免前一个 test 残留 future 干扰。"""
    get_pending()._pending.clear()


# ---------------------------------------------------------------------------
# Test 1: read_file（默认档 allow）→ wrap 后直接返回，不挂起
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_readonly_tool_passthrough(tmp_path: Path) -> None:
    """read_file 在默认档是 allow，wrap 后调用不经审批、直接返回内容。"""
    set_permission_context(interactive=True, ruleset=None)

    # 写一个临时文件，read_file 要求路径在 cwd 内 → 用 monkeypatch cwd 不如直接
    # 在当前 cwd 下写临时文件再读
    import os
    cwd = Path.cwd()
    test_file = cwd / "tmp_test_read_perm.txt"
    try:
        test_file.write_text("hello permission test\n", encoding="utf-8")

        w = wrap_tool(read_file, timeout=5.0)
        result = await w.ainvoke({"path": "tmp_test_read_perm.txt"})
        assert "hello permission test" in result
        # 不应产生任何 pending（allow 直接放行，不挂起）
        assert get_pending()._pending == {}
    finally:
        test_file.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Test 2: run_shell 被 deny → wrap 后调用抛 ToolError
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ask_tool_denied_raises_toolerror() -> None:
    """run_shell 默认档 ask；后台 responder resolve deny → wrap 后调用抛 ToolError。"""
    set_permission_context(interactive=True, ruleset=None)

    async def responder() -> None:
        # 等 gate 把 future 注册进去
        for _ in range(100):
            if get_pending()._pending:
                break
            await asyncio.sleep(0.01)
        rid = next(iter(get_pending()._pending))
        get_pending().resolve(rid, ApprovalReply(decision="deny"))

    w = wrap_tool(run_shell, timeout=10.0)
    task = asyncio.create_task(responder())
    try:
        with pytest.raises(ToolError, match="denied"):
            await w.ainvoke({"command": "echo hi"})
    finally:
        await task

    # deny 完成后 pending 清空（gate finally discard）
    assert get_pending()._pending == {}


# ---------------------------------------------------------------------------
# Test 3: run_shell 被 allow once → wrap 后正常执行返回
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ask_tool_allowed_executes() -> None:
    """run_shell 默认档 ask；responder resolve allow once → wrap 后正常执行并返回输出。"""
    set_permission_context(interactive=True, ruleset=None)

    async def responder() -> None:
        for _ in range(100):
            if get_pending()._pending:
                break
            await asyncio.sleep(0.01)
        rid = next(iter(get_pending()._pending))
        get_pending().resolve(rid, ApprovalReply(decision="allow", scope="once"))

    w = wrap_tool(run_shell, timeout=10.0)
    task = asyncio.create_task(responder())
    result = await w.ainvoke({"command": "echo hello_from_wrap"})
    await task

    assert "hello_from_wrap" in result
    assert get_pending()._pending == {}


# ---------------------------------------------------------------------------
# Test 4: 审批挂起时 cancel task → CancelledError 穿透 + _pending 被清空
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cancel_during_approval_clears_pending() -> None:
    """审批 await 时 task.cancel() → CancelledError 穿透，gate finally 清 pending。"""
    set_permission_context(interactive=True, ruleset=None)

    w = wrap_tool(run_shell, timeout=10.0)

    async def do_call() -> None:
        await w.ainvoke({"command": "echo should_not_run"})

    t = asyncio.create_task(do_call())

    # 等 pending 注册进去后再 cancel
    for _ in range(100):
        if get_pending()._pending:
            break
        await asyncio.sleep(0.01)

    assert get_pending()._pending, "pending 应该有等待中的审批"
    t.cancel()

    with pytest.raises(asyncio.CancelledError):
        await t

    # gate finally 的 discard 应已清空 pending
    assert get_pending()._pending == {}
