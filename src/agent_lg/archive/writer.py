"""ArchiveWriter：把 Part 流追加到 thread 的 .jsonl + 维护 sessions.json。

设计：
- 内部水位 _last_id 标记上次 append 到哪。append_diff 从这之后开始
- 写入失败只 log warning（旁路语义，不影响 agent）
- NullWriter 用作 disabled / oneshot 时的占位
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from agent_lg.archive.index import IndexStore, SessionIndexEntry, make_title
from agent_lg.archive.paths import session_file
from agent_lg.transcript import Part

logger = logging.getLogger(__name__)


class NullWriter:
    """archive disabled / oneshot 模式占位。所有方法 no-op。"""

    def ensure_session(self, *, initial_user_input: str) -> None:  # noqa: ARG002
        return

    def append_diff(self, transcript: Sequence[Part]) -> None:  # noqa: ARG002
        return


class ArchiveWriter:
    """单 thread 的归档器。每 turn 复用一个实例（持有 _last_id 水位）。"""

    def __init__(self, *, thread_id: str, archive_dir: Path) -> None:
        self._thread_id = thread_id
        self._dir = archive_dir
        self._jsonl = session_file(archive_dir, thread_id)
        self._index = IndexStore(archive_dir)
        self._last_id: str | None = None
        self._created_at: datetime | None = None
        self._title: str | None = None
        self._part_count = 0

    def ensure_session(self, *, initial_user_input: str) -> None:
        """首次调用：创建 .jsonl（空文件）+ 写一条 index entry。重复调用幂等。"""
        try:
            self._jsonl.parent.mkdir(parents=True, exist_ok=True)
            self._jsonl.touch(exist_ok=True)

            existing = {e.thread_id: e for e in self._index.load()}
            if self._thread_id in existing:
                e = existing[self._thread_id]
                self._created_at = e.created_at
                self._title = e.title
                self._last_id = e.last_part_id or None
                self._part_count = e.part_count
                return

            now = datetime.now(timezone.utc)
            self._created_at = now
            self._title = make_title(initial_user_input)
            self._index.upsert(
                SessionIndexEntry(
                    thread_id=self._thread_id,
                    created_at=now,
                    updated_at=now,
                    title=self._title,
                    part_count=0,
                    last_part_id="",
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("archive ensure_session failed: %s", exc)

    def append_diff(self, transcript: Sequence[Part]) -> None:
        """把 transcript 中 _last_id 之后的 Part 追加到 .jsonl。失败只 warn。"""
        try:
            new_parts = self._slice_after_watermark(transcript)
            if not new_parts:
                return
            _append_lines(
                self._jsonl,
                [p.model_dump_json() for p in new_parts],
            )
            self._last_id = new_parts[-1].id
            self._part_count += len(new_parts)
            self._update_index_entry()
        except Exception as exc:  # noqa: BLE001
            logger.warning("archive append_diff failed: %s", exc)

    def _slice_after_watermark(self, transcript: Sequence[Part]) -> list[Part]:
        if self._last_id is None:
            return list(transcript)
        idx = -1
        for i, p in enumerate(transcript):
            if p.id == self._last_id:
                idx = i
                break
        if idx < 0:
            # 水位丢了（不该发生但兜底）：从头写会重复。保守：不写
            logger.warning(
                "archive watermark %s not found in transcript; skip append",
                self._last_id,
            )
            return []
        return list(transcript[idx + 1 :])

    def _update_index_entry(self) -> None:
        if self._created_at is None or self._title is None:
            return
        self._index.upsert(
            SessionIndexEntry(
                thread_id=self._thread_id,
                created_at=self._created_at,
                updated_at=datetime.now(timezone.utc),
                title=self._title,
                part_count=self._part_count,
                last_part_id=self._last_id or "",
            )
        )


def _append_lines(path: Path, lines: list[str]) -> None:
    """append 一批行。抽出来是为了在测试里 monkey-patch 模拟 IO 失败。"""
    with path.open("a", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
