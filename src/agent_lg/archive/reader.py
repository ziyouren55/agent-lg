"""归档读取：load_session（单 thread Part 流）+ list_sessions（索引列表）。

只读消费者。Part 反序列化用 pydantic discriminated union。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

from pydantic import Field, TypeAdapter, ValidationError

from agent_lg.archive.index import IndexStore, SessionIndexEntry
from agent_lg.archive.paths import session_file
from agent_lg.transcript import (
    AssistantText,
    Cancelled,
    Compaction,
    FilePart,
    Part,
    StepStart,
    ToolCall,
    ToolResult,
    Transcript,
    TurnEnd,
    UserText,
)

logger = logging.getLogger(__name__)


# Part 各成员有 type: Literal[...] 字段，天然 discriminator。
# 注意：直接用 Annotated[Part, ...] 让 pydantic 拿到 union 成员。
_PartUnion = Annotated[
    UserText
    | AssistantText
    | ToolCall
    | ToolResult
    | StepStart
    | TurnEnd
    | Compaction
    | Cancelled
    | FilePart,
    Field(discriminator="type"),
]
_PartAdapter: TypeAdapter[Part] = TypeAdapter(_PartUnion)


def load_session(archive_dir: Path, thread_id: str) -> Transcript:
    """读 thread 的 .jsonl，返回 Transcript view。损坏 / 未知类型 skip + warn。"""
    path = session_file(archive_dir, thread_id)
    if not path.exists():
        raise FileNotFoundError(f"archive session not found: {path}")

    parts: list[Part] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                parts.append(_PartAdapter.validate_json(line))
            except ValidationError as exc:
                logger.warning(
                    "archive load_session %s line %d: skip (validation): %s",
                    thread_id,
                    lineno,
                    exc.errors()[0].get("msg", "unknown") if exc.errors() else exc,
                )
            except ValueError as exc:
                logger.warning(
                    "archive load_session %s line %d: skip (parse): %s",
                    thread_id,
                    lineno,
                    exc,
                )
    return Transcript.from_parts(parts)


def list_sessions(archive_dir: Path) -> list[SessionIndexEntry]:
    """读 sessions.json，按 updated_at 倒序返回。"""
    entries = IndexStore(archive_dir).load()
    entries.sort(key=lambda e: e.updated_at, reverse=True)
    return entries
