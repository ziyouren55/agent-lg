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

    def append_new(self, parts: Sequence[Part]) -> None:  # noqa: ARG002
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
        """喂全量 transcript,按 _last_id 水位切片只追加新部分。失败只 warn。

        契约:调用方传"包含历史 + 新内容"的全量 list。typically 用于
        on_chain_end 后从 aget_state 拿完整 snapshot 的场景。

        水位丢失(全量里找不到 _last_id)是真异常——续命 thread 的全量必须
        含上次的水位 part,否则说明数据被截断或调用方传错。
        """
        try:
            new_parts = self._slice_after_watermark(transcript)
            if not new_parts:
                return
            self._write(new_parts)
        except Exception as exc:  # noqa: BLE001
            logger.warning("archive append_diff failed: %s", exc)

    def append_new(self, parts: Sequence[Part]) -> None:
        """直接落盘 + 推进水位。调用方明确知道这些 part 还没归档过。

        契约:调用方负责保证 parts 不与已归档内容重复。typically 用于
        run_turn 入口把 inputs["transcript"] 预写——拿到的是 runtime
        自己造的新 UserText,跟 LangGraph checkpoint 时机无关。
        """
        try:
            if not parts:
                return
            self._write(list(parts))
        except Exception as exc:  # noqa: BLE001
            logger.warning("archive append_new failed: %s", exc)

    def _write(self, new_parts: list[Part]) -> None:
        """落盘 + 推进水位 + 刷索引。两种 append 路径共用。"""
        _append_lines(
            self._jsonl,
            [p.model_dump_json() for p in new_parts],
        )
        self._last_id = new_parts[-1].id
        self._part_count += len(new_parts)
        self._update_index_entry()

    def _slice_after_watermark(self, transcript: Sequence[Part]) -> list[Part]:
        if self._last_id is None:
            return list(transcript)
        idx = -1
        for i, p in enumerate(transcript):
            if p.id == self._last_id:
                idx = i
                break
        if idx < 0:
            # 全量里找不到水位 = 数据真异常(续命 thread 的全量必须含历史水位)。
            # 保守不写,避免重复落盘。入口预写场景应走 append_new,不来这。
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
