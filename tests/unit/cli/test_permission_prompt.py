"""test_permission_prompt.py — decode_choice 纯函数单测 + prompt_and_resolve 异常边界测试。

decode_choice：纯函数，直接测。
prompt_and_resolve：mock PromptSession（外部键盘边界，等价 mock LLM），
  测试异常信号穿透和 fail-safe deny 语义。合法 mock 边界：键盘 I/O 层，
  不 mock decode_choice / prompt_and_resolve 本身（遵三条红线红线1）。
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from agent_lg.cli.permission_prompt import decode_choice
from agent_lg.permissions.models import ApprovalRequest
from agent_lg.permissions.pending import get_pending


# ---------------------------------------------------------------------------
# decode_choice 纯函数
# ---------------------------------------------------------------------------

def test_decode_choice_once() -> None:
    reply = decode_choice("1")
    assert reply.decision == "allow" and reply.scope == "once"


def test_decode_choice_session() -> None:
    reply = decode_choice("2")
    assert reply.decision == "allow" and reply.scope == "session"


def test_decode_choice_deny() -> None:
    reply = decode_choice("3")
    assert reply.decision == "deny"


def test_decode_choice_invalid_defaults_deny() -> None:
    # 非法输入安全默认 deny（fail-safe）
    reply = decode_choice("x")
    assert reply.decision == "deny"


# ---------------------------------------------------------------------------
# prompt_and_resolve 异常边界：KeyboardInterrupt / CancelledError / EOFError
# ---------------------------------------------------------------------------

def _make_request(rid: str = "test-req-1") -> ApprovalRequest:
    return ApprovalRequest(
        request_id=rid,
        tool_name="test_tool",
        args_summary="{}",
        reason="test",
        options=["once", "session", "deny"],
    )


@pytest.mark.asyncio
async def test_ctrl_c_propagates_not_swallowed() -> None:
    """KeyboardInterrupt（Ctrl+C）必须穿透，不能被吞成 deny。

    - prompt_and_resolve 应 raise KeyboardInterrupt
    - future 不应被 resolve（request_id 仍在 _pending 或 future 未 done）
    """
    from agent_lg.cli.permission_prompt import prompt_and_resolve

    req = _make_request("ctrl-c-req")
    # 注册 future，以便验证它没有被 resolve
    fut = get_pending().create(req.request_id)

    try:
        with patch(
            "agent_lg.cli.permission_prompt.PromptSession.prompt_async",
            new_callable=AsyncMock,
            side_effect=KeyboardInterrupt,
        ):
            with pytest.raises(KeyboardInterrupt):
                await prompt_and_resolve(req)

        # future 不应被 resolve
        assert not fut.done(), "KeyboardInterrupt 不应 resolve future（应穿透让 REPL 取消整轮）"
    finally:
        # 清理：防止 future 挂起影响其他测试
        get_pending().discard(req.request_id)
        if not fut.done():
            fut.cancel()


@pytest.mark.asyncio
async def test_cancelled_error_propagates() -> None:
    """asyncio.CancelledError 必须穿透，不能被吞成 deny。"""
    from agent_lg.cli.permission_prompt import prompt_and_resolve

    req = _make_request("cancel-req")
    fut = get_pending().create(req.request_id)

    try:
        with patch(
            "agent_lg.cli.permission_prompt.PromptSession.prompt_async",
            new_callable=AsyncMock,
            side_effect=asyncio.CancelledError,
        ):
            with pytest.raises(asyncio.CancelledError):
                await prompt_and_resolve(req)

        assert not fut.done(), "CancelledError 不应 resolve future（应穿透让 REPL 取消整轮）"
    finally:
        get_pending().discard(req.request_id)
        if not fut.done():
            fut.cancel()


@pytest.mark.asyncio
async def test_eof_still_deny() -> None:
    """EOFError（Ctrl+D）走 fail-safe deny（不是取消信号，维持原语义）。"""
    from agent_lg.cli.permission_prompt import prompt_and_resolve

    req = _make_request("eof-req")
    fut = get_pending().create(req.request_id)

    with patch(
        "agent_lg.cli.permission_prompt.PromptSession.prompt_async",
        new_callable=AsyncMock,
        side_effect=EOFError,
    ):
        await prompt_and_resolve(req)  # 不应 raise

    assert fut.done(), "EOFError 应 fail-safe resolve 成 deny"
    result = fut.result()
    assert result.decision == "deny", f"EOFError 应 deny，got {result.decision}"
