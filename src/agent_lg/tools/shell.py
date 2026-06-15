"""run_shell 工具：经 /bin/sh -c 跑命令，30s 默认超时 + 30KB 截断 + SIGTERM→KILL 清理。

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

_MAX_BYTES = 30_000  # 收紧到 30KB; LLM 可消化量级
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
        输出超 30KB 截断，尾部加 "[output truncated, ...]"。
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

    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=str(Path.cwd()),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    # 自起 read_task 读全部 stdout（不限长）。
    # 不用 wait_for(communicate())：超时被 cancel 时已读到的部分会丢。
    # 截断在 _format_output 里按字节数做，这里不限制读取量：
    # 若限制读取量（如 read(N+1)），子进程还有未读 bytes 时 pipe 写端会阻塞，
    # 子进程挂死无法关闭 pipe，read_task 和进程形成死锁。
    assert proc.stdout is not None  # PIPE 已声明
    read_task = asyncio.create_task(proc.stdout.read())
    try:
        try:
            stdout_b = await asyncio.wait_for(
                asyncio.shield(read_task), timeout=timeout_seconds
            )
            await proc.wait()
            return _format_output(proc.returncode or 0, stdout_b)
        except asyncio.TimeoutError:
            stdout_b = await _terminate_and_collect(proc, read_task)
            return _format_output(proc.returncode or -1, stdout_b, timed_out=True)
    except asyncio.CancelledError:
        # 重要：cancel 时清进程后再 re-raise，配合 REPL SIGINT 守护
        await _terminate_and_collect(proc, read_task)
        raise


async def _terminate_and_collect(
    proc: asyncio.subprocess.Process, read_task: asyncio.Task[bytes]
) -> bytes:
    """SIGTERM → 5s grace → SIGKILL → 收 read_task 已读到的输出。"""
    if proc.returncode is None:
        try:
            proc.terminate()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=_GRACE_SEC)
        except asyncio.TimeoutError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
    # 进程已死，stdout EOF，read_task 自然返回已积攒的 bytes
    try:
        return await read_task
    except (asyncio.CancelledError, Exception):
        return b""


def _format_output(
    exit_code: int, stdout_b: bytes, *, timed_out: bool = False
) -> str:
    truncated = False
    extra_bytes = 0
    if len(stdout_b) > _MAX_BYTES:
        extra_bytes = len(stdout_b) - _MAX_BYTES
        stdout_b = stdout_b[:_MAX_BYTES]
        truncated = True
    text = stdout_b.decode("utf-8", errors="replace")
    if truncated:
        text += (
            f"\n[output truncated, {extra_bytes} bytes more]\n"
            f"Hint: re-run the command piping through | head -100 or | tail -100, "
            f"or narrow the filter (e.g. grep | sed)."
        )
    if timed_out:
        text += "\n[timeout: process killed]"
    return f"exit code: {exit_code}\n{text}"
