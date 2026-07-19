"""Per-thread 提炼水位存储。

CursorStore 维护 .cursor.json，记录每个 thread 最后一次提炼到的 part_id，
供 B4 调度器判断哪些 Part 是新的、尚未被提炼。

文件格式（JSON 对象）：
    {"thread-abc": "part-uuid-1", "thread-def": "part-uuid-2"}

并发安全：set() 使用阻塞 flock（LOCK_EX）序列化所有写入，与 A3 store.py 相同模式。
"""
from __future__ import annotations

import fcntl
import json
import logging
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
            try:
                path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            except OSError:
                logger.warning("CursorStore.set: failed to write %s", path, exc_info=True)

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
