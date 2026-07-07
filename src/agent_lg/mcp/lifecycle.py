"""stdio server 的优雅关闭阶梯。

规则(学 CC + OC):
1. SIGINT → 等 sigint_wait_ms
2. SIGTERM → 等 sigterm_wait_ms
3. SIGKILL

每一步:先 psutil 收集 root + 所有子孙 pid 一起发信号,再 wait。理由:npx
之类的 wrapper 会 fork 出真正的 server 进程,只杀 root 会留孤儿。

Windows 上 SIGINT 语义不同,fallback 到直接 SIGTERM。
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal

import psutil

_logger = logging.getLogger(__name__)


def _is_alive(pid: int) -> bool:
    """True iff the pid exists AND is not a zombie.

    Zombie processes are reaped by their parent but still occupy a pid slot;
    they cannot receive signals and hold no resources — treat them as gone.

    On some hardened OS configurations querying a system process status raises
    AccessDenied.  We conservatively treat those pids as alive: the signal
    ladder will still attempt to send, and _send_signal absorbs PermissionError.
    """
    try:
        p = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return False
    try:
        return p.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True   # cannot determine → conservatively alive


def _collect_family(root_pid: int) -> list[int]:
    """返回 [root_pid, *children_recursive],已死/zombie 的 pid 全部排除。"""
    try:
        root = psutil.Process(root_pid)
    except psutil.NoSuchProcess:
        return []
    result: list[int] = [root_pid]
    try:
        for child in root.children(recursive=True):
            result.append(child.pid)
    except psutil.NoSuchProcess:
        pass
    return [pid for pid in result if _is_alive(pid)]


def _send_signal(pid: int, sig: signal.Signals) -> None:
    """给单个 pid 发信号,已死或没权限 → 记 debug 后忽略。"""
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass
    except PermissionError as exc:
        _logger.debug("cannot signal %s pid=%d: %s", sig.name, pid, exc)


async def _wait_until_gone(pids: list[int], timeout_ms: int) -> list[int]:
    """轮询 pid 是否消失(zombie 视为已消失),最多等 timeout_ms ms。

    timeout_ms=0 → 只做一次同步 alive 判定,不 sleep,不进入 loop。
    返回仍存活(非 zombie)的 pid 列表。
    """
    if timeout_ms <= 0:
        return [pid for pid in pids if _is_alive(pid)]
    loop = asyncio.get_running_loop()
    deadline = loop.time() + (timeout_ms / 1000.0)
    poll_interval = min(0.02, timeout_ms / 1000.0 / 5)
    while loop.time() < deadline:
        alive = [pid for pid in pids if _is_alive(pid)]
        if not alive:
            return []
        await asyncio.sleep(poll_interval)
    return [pid for pid in pids if _is_alive(pid)]


async def shutdown_stdio_process(
    pid: int,
    *,
    sigint_wait_ms: int = 100,
    sigterm_wait_ms: int = 400,
) -> None:
    """SIGINT → SIGTERM → SIGKILL 阶梯递进。

    - 首次收集 root + 子孙 pid(一次性快照),后续复用该快照
      理由:SIGINT 可能令 shell wrapper 快速退出并让子进程 reparent 到 PID 1,
      此后 psutil 通过 root pid 再 walk 就找不到它了。快照保证孤儿也被跟进处理。
    - 每步只对仍存活(非 zombie)的 pid 发信号
    - 每步 wait 上限用参数控制,便于测试提速
    - 全程不 raise,caller 可以在 finally 无脑调用
    """
    is_windows = os.name == "nt"

    # 一次性收集全家桶 — 包括将来可能因 root 退出而 reparent 的子孙
    initial_family = _collect_family(pid)
    if not initial_family:
        return

    # Step 1: SIGINT (POSIX only)
    if not is_windows:
        alive = [p for p in initial_family if _is_alive(p)]
        for p in alive:
            _send_signal(p, signal.SIGINT)
        remaining = await _wait_until_gone(initial_family, sigint_wait_ms)
        if not remaining:
            return

    # Step 2: SIGTERM
    alive = [p for p in initial_family if _is_alive(p)]
    if not alive:
        return
    for p in alive:
        _send_signal(p, signal.SIGTERM)
    remaining = await _wait_until_gone(initial_family, sigterm_wait_ms)
    if not remaining:
        return

    # Step 3: SIGKILL
    alive = [p for p in initial_family if _is_alive(p)]
    for p in alive:
        _send_signal(p, signal.SIGKILL)
    # 不等 SIGKILL 的 wait,交给 OS
