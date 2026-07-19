"""CLI 审批交互：渲染请求 → 读单键 → resolve future。

decode_choice 纯函数（键→reply）单测覆盖；
prompt_and_resolve 读键盘走手测清单（mydocs/manual-tests/permission.md）。

非法输入（含 Ctrl+C / EOF / 空行）安全默认 deny（fail-safe）：
  decode_choice 对任何非 "1"/"2" 键均返 deny。
  prompt_and_resolve 的 except BaseException 兜底同样 deny，不让审批交互
  崩掉整个 render 循环。
"""
from __future__ import annotations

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
    任何异常（EOF / KeyboardInterrupt / 键盘读失败）均 fail-safe 为 deny，
    不让交互崩掉 render 循环。
    """
    try:
        session: PromptSession[str] = PromptSession()
        with patch_stdout():
            raw = await session.prompt_async(
                f"[审批] {request.tool_name}: {request.args_summary}\n"
                f"  原因: {request.reason}\n"
                f"  1 允许一次  2 本会话允许  3 拒绝 > "
            )
        key = raw.strip()
    except BaseException:
        # EOF / KeyboardInterrupt / PromptSession 失败 → 安全默认 deny
        _logger.debug("permission prompt 读键盘失败，fail-safe deny (request_id=%s)", request.request_id)
        key = "3"
    get_pending().resolve(request.request_id, decode_choice(key))
