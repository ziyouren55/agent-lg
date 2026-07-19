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

Ctrl+C 软路径（方案A，2026-07-19）：
  审批 PromptSession 装自定义 c-c binding，复用主 REPL（StdinInputSource）已验证
  的范式。binding 内：cancel_event.set() + app.exit()（不带 exception）。
  prompt_async 返回 None 时**直接 return，不 resolve future**，让 cancel_event
  触发的 REPL 取消链（token.cancel → task.cancel → CancelledError → gate discard）
  去清理。这与"Ctrl+D/读失败 → fail-safe deny"的路径严格分开。
  cancel_event 为 None（web renderer / 测试未传）时不装 binding，退化为原有语义
  （裸 PromptSession，Ctrl+C 抛 KI 穿透）——CLI 主路径必须传。
"""
from __future__ import annotations

import asyncio
import logging

from prompt_toolkit import PromptSession
from prompt_toolkit.key_binding import KeyBindings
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


async def prompt_and_resolve(
    request: ApprovalRequest,
    *,
    cancel_event: asyncio.Event | None = None,
) -> None:
    """读单键 1/2/3，resolve 对应 pending future。

    用 prompt_toolkit PromptSession + patch_stdout 保证与 Rich 输出兼容。

    - cancel_event 不为 None 时，装自定义 c-c binding（复用主 REPL 范式）：
        Ctrl+C → cancel_event.set() + app.exit()（干净退出返回 None）。
        prompt_async 返回 None 时直接 return，**不 resolve future**。
        让 cancel_event 触发的 REPL 取消链（token.cancel → CancelledError → gate discard）接管。
    - cancel_event 为 None 时，裸 PromptSession（无 c-c binding 覆盖），
        Ctrl+C 抛 KI 穿透（旧语义，Web renderer 路径）。
    - 正常输入 / Exception（EOF/Ctrl+D 等）→ resolve future（fail-safe deny）。
    - asyncio.CancelledError → 不 resolve，直接 raise，穿透到 REPL 整轮取消逻辑。
    """
    try:
        if cancel_event is not None:
            kb = KeyBindings()

            @kb.add("c-c")
            def _handle_ctrl_c(event: object) -> None:
                # 审批期 Ctrl+C：复用主 REPL（StdinInputSource）已验证的范式。
                # is_set 幂等哨防双击重入（对齐 StdinInputSource._handle_ctrl_c）。
                if cancel_event.is_set():
                    return
                cancel_event.set()
                event.app.exit()  # type: ignore[attr-defined]  # 无 exception → 干净返回 None

            session: PromptSession[str] = PromptSession(key_bindings=kb)
        else:
            session = PromptSession()

        with patch_stdout():
            raw = await session.prompt_async("选择 [1/2/3] > ")

        # Ctrl+C 软路径：binding 让 prompt_async 干净返回 None（无 exception）。
        # 此时 cancel_event 已被 set，REPL 主循环 asyncio.wait 会观察到并调
        # _request_cancel → token.cancel + task.cancel → 工具 await future 收
        # CancelledError → gate finally discard 清注册表。
        # 绝对不能在这里 resolve future——那会把 Ctrl+C 静默吞成 deny（旧 bug）。
        if raw is None:
            return

        key = raw.strip()
    except asyncio.CancelledError:
        # CancelledError：任务被 cancel，必须穿透，不 resolve future。
        raise
    except Exception:
        # EOF（Ctrl+D）/ 空行 / PromptSession 失败 → fail-safe deny
        _logger.debug("permission prompt 读键盘失败，fail-safe deny (request_id=%s)", request.request_id)
        key = "3"
    get_pending().resolve(request.request_id, decode_choice(key))
