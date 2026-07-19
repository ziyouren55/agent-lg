"""CLI 审批交互：渲染请求 → 读单键 → resolve future。

decode_choice 纯函数（键→reply）单测覆盖；
prompt_and_resolve 读键盘走手测清单（mydocs/manual-tests/permission.md）。

异常语义：
  KeyboardInterrupt / asyncio.CancelledError：取消信号，必须穿透到 REPL 整轮
    取消逻辑（SIGINT → cancel token → CancelledError 穿透 → cancel 补偿路径）。
    不 resolve future——REPL 的 cancel 补偿（gate finally discard + turn 级补偿）
    会接管清理。
  Exception（含 EOFError/Ctrl+D、空行、键盘读失败）：fail-safe deny，
    不让审批交互崩掉 render 循环。
"""
from __future__ import annotations

import asyncio
import logging

from prompt_toolkit import PromptSession
from prompt_toolkit.patch_stdout import patch_stdout

from agent_lg.permissions.models import ApprovalReply, ApprovalRequest
from agent_lg.permissions.pending import get_pending

_logger = logging.getLogger(__name__)


def decode_choice(key: str) -> ApprovalReply:
    """纯函数：键盘输入 → ApprovalReply。

    "1" → allow once
    "2" → allow session
    任何其他输入（含 "3"、非法字符、空串）→ deny（fail-safe）
    """
    if key == "1":
        return ApprovalReply(decision="allow", scope="once")
    if key == "2":
        return ApprovalReply(decision="allow", scope="session")
    # "3" 或任何非法输入 → 安全默认 deny
    return ApprovalReply(decision="deny")


async def prompt_and_resolve(request: ApprovalRequest) -> None:
    """读单键 1/2/3，resolve 对应 pending future。

    用 prompt_toolkit PromptSession + patch_stdout 保证与 Rich 输出兼容。

    - 正常输入 / Exception（EOF/Ctrl+D 等）→ resolve future（fail-safe deny）。
    - KeyboardInterrupt / asyncio.CancelledError → 不 resolve，直接 raise，
      穿透到 REPL 整轮取消逻辑。
    """
    try:
        session: PromptSession[str] = PromptSession()
        with patch_stdout():
            raw = await session.prompt_async("选择 [1/2/3] > ")
        key = raw.strip()
    except (KeyboardInterrupt, asyncio.CancelledError):
        # Ctrl+C / 取消信号：必须穿透到 REPL 整轮取消逻辑，绝不吞成 deny。
        # 穿透前不 resolve future——REPL 的 cancel 补偿（gate finally discard +
        # turn 级补偿）会接管清理。
        raise
    except Exception:
        # EOF（Ctrl+D）/ 空行 / PromptSession 失败 → fail-safe deny
        _logger.debug("permission prompt 读键盘失败，fail-safe deny (request_id=%s)", request.request_id)
        key = "3"
    get_pending().resolve(request.request_id, decode_choice(key))
