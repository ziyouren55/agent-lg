"""CLI 通用交互式 UX 原语:确认框 + 选择框。

纯 prompt_toolkit 封装,零 domain 耦合。domain 知识(怎么画一行、返哪个字段)
由 caller 通过 render_row 回调 + 取字段注入。

⚠️ tty 独占:confirm / pick 都是 pt 交互,独占 tty raw mode,与 REPL 主循环
stdin_source.read_line 抢同一 tty。只能在主循环 read_line 之外的时机调用
(如 slash dispatch,那时主 read_line 已返回);否则挂死。
"""
from __future__ import annotations

import logging

from prompt_toolkit import PromptSession

logger = logging.getLogger(__name__)


async def confirm(prompt: str, *, default: bool = False) -> bool:
    """y/N 确认框。返 True=确认,False=否/取消。

    判定:输入 strip().lower() 为 "y"/"yes" → True;空输入 → default;
    其余任何非空输入(含 "n"/"no" 及乱敲)→ False。Esc/Ctrl+C(KeyboardInterrupt)
    / Ctrl+D(EOFError)→ default。

    危险操作传 default=False:任何手滑/逆境都安全落到"不执行"。

    ⚠️ tty 独占,见模块 docstring。
    """
    session: PromptSession[str] = PromptSession()
    suffix = " [Y/n] " if default else " [y/N] "
    try:
        answer = await session.prompt_async(prompt + suffix)
    except (KeyboardInterrupt, EOFError):
        return default
    text = answer.strip().lower()
    if not text:
        return default
    return text in ("y", "yes")
