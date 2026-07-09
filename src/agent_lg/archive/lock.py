"""thread_id 级文件锁,防两个进程同时 resume 同一 session。

fcntl.flock 是 POSIX API(macOS / Linux 都有)。Windows 需 msvcrt,首版不做。
锁文件放在 ``<archive_dir>/threads/<thread_id>.lock``,与 JSONL 同目录。
"""
from __future__ import annotations

import fcntl
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from agent_lg.errors import SessionLockError

logger = logging.getLogger(__name__)


@contextmanager
def acquire_thread_lock(archive_dir: Path, thread_id: str) -> Iterator[None]:
    """独占持有 <archive_dir>/threads/<thread_id>.lock,失败抛 SessionLockError。

    ``fcntl.LOCK_EX | fcntl.LOCK_NB`` 语义:
    - LOCK_EX:独占锁,其他进程 acquire 会失败
    - LOCK_NB:非阻塞,冲突立即抛 BlockingIOError(否则会阻塞)

    进程崩溃 → 内核自动释放,不会有 stale lock。
    """
    lock_dir = archive_dir / "threads"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{thread_id}.lock"
    fh = lock_path.open("w")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fh.close()
            raise SessionLockError(
                f"session {thread_id[:8]} 已被另一个进程使用"
            ) from exc
        logger.debug("acquired lock: %s", lock_path)
        try:
            yield
        finally:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                logger.warning("failed to release lock %s", lock_path, exc_info=True)
    finally:
        fh.close()
