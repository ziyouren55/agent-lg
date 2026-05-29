"""run_shell 工具：经 /bin/sh -c 跑命令，30s 默认超时 + 200KB 截断 + SIGTERM→KILL 清理。

设计原则（详见 mydocs/specs/2026-05-29-run-shell-tool-design.md）：
- cwd 锁在 Path.cwd()，跨目录靠 `cd x && cmd`
- stdin 始终关，避免交互式挂死
- stderr 合流 stdout，给 LLM 简化视图
- 超时 / 取消用 SIGTERM(15) → 5s grace → SIGKILL(9) 清理
- CancelledError 不吞——配合 REPL SIGINT 守护合成 [CANCELLED] ToolMessage
- 仅 Unix；Windows 直接 raise，不静默降级
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from langchain_core.tools import tool

from agent_lg.errors import ToolError

_MAX_BYTES = 200_000
_GRACE_SEC = 5.0
_TIMEOUT_MIN = 1
_TIMEOUT_MAX = 600


@tool
async def run_shell(command: str, timeout_seconds: int = 30) -> str:
    """运行 shell 命令（经 /bin/sh -c）。

    支持管道、重定向、&& 链、$VAR 展开。stderr 合流到 stdout 一并返回。

    Args:
        command: 要执行的 shell 命令字符串。不能为空。
        timeout_seconds: 超时秒数，默认 30，范围 1~600。
            超时会先 SIGTERM、5 秒宽限后 SIGKILL，返回非零 exit 与已收到的输出。

    Returns:
        "exit code: N\\n<合流后的 stdout+stderr>"
        输出超 200KB 截断，尾部加 "[output truncated, ...]"。
        超时尾部加 "[timeout: process killed]"。

    限制：
        - cwd 锁定在调用进程的 cwd；跨目录用 `cd x && cmd`
        - stdin 始终关闭；要喂数据用 heredoc 或 echo 管道
        - 仅支持 Unix（macOS / Linux），Windows 抛 ToolError
    """
    if sys.platform == "win32":
        raise ToolError("run_shell 当前仅支持 Unix（macOS / Linux）")
    if not command or not command.strip():
        raise ToolError("command 不能为空")
    if not (_TIMEOUT_MIN <= timeout_seconds <= _TIMEOUT_MAX):
        raise ToolError(
            f"timeout_seconds 必须在 {_TIMEOUT_MIN}~{_TIMEOUT_MAX} 之间，得到 {timeout_seconds}"
        )

    raise NotImplementedError("subprocess 路径在 Task 2 实现")
