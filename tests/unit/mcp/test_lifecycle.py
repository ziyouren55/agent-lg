"""mcp/lifecycle.py: shutdown_stdio_process 阶梯 + 子孙 pid 收集。

启真实 python 子进程测,只有 POSIX。
"""
from __future__ import annotations

import subprocess
import sys
import time

import psutil
import pytest

from agent_lg.mcp.lifecycle import _collect_family, _is_alive, shutdown_stdio_process


pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX-only signal ladder"
)


def _spawn_sleeper() -> subprocess.Popen[bytes]:
    """启一个 python 子进程 sleep 30s。"""
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _spawn_with_child() -> subprocess.Popen[bytes]:
    """启一个 shell 里再 fork 一个 python sleeper,验递归收集。"""
    return subprocess.Popen(
        [
            "sh", "-c",
            f"{sys.executable} -c 'import time; time.sleep(30)' & wait",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


async def test_shutdown_kills_single_process() -> None:
    proc = _spawn_sleeper()
    try:
        assert proc.poll() is None
        await shutdown_stdio_process(proc.pid, sigint_wait_ms=50, sigterm_wait_ms=100)
        # 给 OS 一点时间收尸
        for _ in range(20):
            if proc.poll() is not None:
                break
            time.sleep(0.05)
        assert proc.poll() is not None, "process should have exited"
    finally:
        if proc.poll() is None:
            proc.kill()


async def test_shutdown_kills_grandchildren() -> None:
    """启动 sh -> python sleeper,shutdown 应把 python 子进程也杀掉。"""
    proc = _spawn_with_child()
    try:
        # 给 shell 一点时间 fork python
        time.sleep(0.5)
        parent = psutil.Process(proc.pid)
        # 有子进程
        assert len(parent.children(recursive=True)) >= 1
        family_before = _collect_family(proc.pid)
        assert len(family_before) >= 2

        await shutdown_stdio_process(proc.pid, sigint_wait_ms=50, sigterm_wait_ms=100)
        # 等所有相关 pid 都消失(zombie 视为已消失)
        for _ in range(40):
            still_alive = [
                pid for pid in family_before if _is_alive(pid)
            ]
            if not still_alive:
                break
            time.sleep(0.05)
        remaining = [pid for pid in family_before if _is_alive(pid)]
        assert remaining == [], f"still alive: {remaining}"
    finally:
        if proc.poll() is None:
            proc.kill()


async def test_shutdown_on_already_dead_pid_is_noop() -> None:
    """对已死的 pid 调 shutdown 不该抛。"""
    proc = _spawn_sleeper()
    proc.kill()
    proc.wait(timeout=2)
    # 应无异常
    await shutdown_stdio_process(proc.pid, sigint_wait_ms=10, sigterm_wait_ms=10)


def test_collect_family_returns_root_plus_descendants() -> None:
    proc = _spawn_with_child()
    try:
        time.sleep(0.3)
        family = _collect_family(proc.pid)
        assert proc.pid in family
        # 至少还有一个子进程
        assert len(family) >= 2
    finally:
        proc.kill()
        proc.wait(timeout=2)


def test_collect_family_dead_returns_empty() -> None:
    proc = _spawn_sleeper()
    proc.kill()
    proc.wait(timeout=2)
    assert _collect_family(proc.pid) == []
