"""Per-thread 提炼水位存储。

CursorStore 维护 .cursor.json，记录每个 thread 最后一次提炼到的 part_id，
供 B4 调度器判断哪些 Part 是新的、尚未被提炼。

文件格式（JSON 对象）：
    {"thread-abc": "part-uuid-1", "thread-def": "part-uuid-2"}

并发安全：set() 使用阻塞 flock（LOCK_EX）序列化所有写入，与 A3 store.py 相同模式。
写入通过 write-temp-then-atomic-rename（os.replace）完成，确保 get() 始终读到
完整的旧文件或完整的新文件，消除 partial-write 竞态。
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from agent_lg.memory.paths import cursor_file

logger = logging.getLogger(__name__)


class CursorStore:
    """Per-thread watermark store backed by .cursor.json."""

    def __init__(self, memory_dir: Path) -> None:
        self._dir = memory_dir

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, thread_id: str) -> str:
        """Return the last-extracted part_id for *thread_id*, or '' if absent."""
        data = self._read_safe()
        return data.get(thread_id, "")

    def set(self, thread_id: str, part_id: str) -> None:
        """Persist *part_id* as the watermark for *thread_id*.

        Uses a blocking flock to serialise concurrent writers; performs a
        read-modify-write so other threads' entries are preserved.
        """
        self._dir.mkdir(parents=True, exist_ok=True)
        path = cursor_file(self._dir)

        with self._lock():
            data = self._read_safe()
            data[thread_id] = part_id
            dir_ = path.parent
            fd, tmp = tempfile.mkstemp(dir=dir_, prefix=".cursor.", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(json.dumps(data, ensure_ascii=False))
                os.replace(tmp, path)  # atomic on POSIX: reader sees old-complete or new-complete
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                logger.warning("CursorStore.set: failed to write %s", path, exc_info=True)
                raise

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_safe(self) -> dict[str, str]:
        """Read .cursor.json; return {} on missing file, corrupt JSON, or I/O error."""
        path = cursor_file(self._dir)
        if not path.exists():
            return {}
        try:
            text = path.read_text(encoding="utf-8")
            data = json.loads(text)
            if not isinstance(data, dict):
                logger.warning("CursorStore: unexpected type in %s, treating as empty", path)
                return {}
            return data  # type: ignore[return-value]
        except (json.JSONDecodeError, OSError):
            logger.warning("CursorStore: failed to read/parse %s, treating as empty", path, exc_info=True)
            return {}

    @contextmanager
    def _lock(self) -> Iterator[None]:
        """Blocking exclusive flock, mirroring A3 store.py's _lock idiom."""
        lock_path = self._dir / ".cursor.lock"
        fh = lock_path.open("a")
        try:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)  # blocking
            except OSError:
                logger.warning("CursorStore._lock: failed to acquire flock %s", lock_path, exc_info=True)
                fh.close()
                raise
            logger.debug("acquired cursor lock: %s", lock_path)
            try:
                yield
            finally:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    logger.warning("CursorStore._lock: failed to release flock %s", lock_path, exc_info=True)
        finally:
            fh.close()
