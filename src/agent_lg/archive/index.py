"""sessions.json 索引读写。

每条 entry 描述一个 thread。upsert 按 thread_id 替换。
写文件用 tmp + os.rename 套路，崩溃不会留半截 json。
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from agent_lg.archive.paths import index_file

logger = logging.getLogger(__name__)

_TITLE_MAX = 50


class SessionIndexEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    thread_id: str
    created_at: datetime
    updated_at: datetime
    title: str
    part_count: int
    last_part_id: str


def make_title(text: str) -> str:
    """首条 user 输入 → title：strip + 换行换空格 + 截断 50 字。"""
    flat = text.replace("\n", " ").replace("\r", " ").strip()
    return flat[:_TITLE_MAX]


class IndexStore:
    """sessions.json 读写。entry 列表按 thread_id 唯一。"""

    def __init__(self, archive_dir: Path) -> None:
        self._dir = archive_dir
        self._path = index_file(archive_dir)

    def load(self) -> list[SessionIndexEntry]:
        if not self._path.exists():
            return []
        try:
            raw = self._path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("archive index 解析失败，按空处理: %s", exc)
            return []
        out: list[SessionIndexEntry] = []
        for item in data or []:
            try:
                out.append(SessionIndexEntry.model_validate(item))
            except Exception as exc:  # noqa: BLE001
                logger.warning("archive index entry 跳过（格式不对）: %s", exc)
        return out

    def upsert(self, entry: SessionIndexEntry) -> None:
        """按 thread_id 替换；不存在则追加。tmp + os.rename 原子写。"""
        self._dir.mkdir(parents=True, exist_ok=True)
        existing = self.load()
        merged: list[SessionIndexEntry] = [
            e for e in existing if e.thread_id != entry.thread_id
        ]
        merged.append(entry)
        payload = json.dumps(
            [e.model_dump(mode="json") for e in merged],
            ensure_ascii=False,
            indent=2,
        )
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self._path)
