"""acquire_thread_lock 单元测试。

对齐 spec §2.2 / §5.1。fcntl.flock 独占锁,防两个进程同时 resume 同 thread_id。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.archive.lock import acquire_thread_lock
from agent_lg.errors import SessionLockError


def test_single_acquire_ok(tmp_path: Path) -> None:
    """单次 acquire + 正常退出 → OK,不抛。"""
    with acquire_thread_lock(tmp_path, "t1"):
        pass  # 拿到锁就 release


def test_creates_threads_dir(tmp_path: Path) -> None:
    """archive_dir/threads/ 不存在时自动创建。"""
    assert not (tmp_path / "threads").exists()
    with acquire_thread_lock(tmp_path, "t1"):
        pass
    assert (tmp_path / "threads").exists()
    assert (tmp_path / "threads" / "t1.lock").exists()


def test_double_acquire_same_thread_raises(tmp_path: Path) -> None:
    """同一进程二次 acquire 同 thread_id → 抛 SessionLockError。

    fcntl.flock 在同进程也是独占语义(POSIX)。
    """
    with acquire_thread_lock(tmp_path, "t1"):
        with pytest.raises(SessionLockError, match="t1"):
            with acquire_thread_lock(tmp_path, "t1"):
                pass


def test_release_then_reacquire(tmp_path: Path) -> None:
    """release 后可重新 acquire —— 锁本身可复用。"""
    with acquire_thread_lock(tmp_path, "t1"):
        pass
    # 出 with 块后应可再拿
    with acquire_thread_lock(tmp_path, "t1"):
        pass
