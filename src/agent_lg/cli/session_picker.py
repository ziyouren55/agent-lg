"""session picker:通用 pick 的 session 专属薄封装。

domain 逻辑(怎么把 SessionIndexEntry 画成一行、取 thread_id)留这里;
通用 ↑↓ 选单骨架在 cli/prompts.pick。
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence

from agent_lg.archive.index import SessionIndexEntry
from agent_lg.cli.format import relative_time
from agent_lg.cli.prompts import pick


def _format_session_row(
    entry: SessionIndexEntry, selected: bool, now: datetime
) -> tuple[str, str]:
    """session 专属行渲染。格式: [▸/空] <rel_time> <part_count> <title>。"""
    cursor = "▸" if selected else " "
    rel = relative_time(entry.updated_at, now=now).ljust(10)
    count = f"{entry.part_count} msgs".ljust(8)
    title = entry.title or "(untitled)"
    style = "class:picker.selected" if selected else "class:picker.row"
    return style, f"{cursor} {rel} {count} {title}\n"


async def pick_session(entries: Sequence[SessionIndexEntry]) -> str | None:
    """交互式选 session,返 thread_id 或 None(用户取消/空)。签名与返回不变。"""
    if not entries:
        return None
    now = datetime.now(timezone.utc)
    selected = await pick(
        entries,
        render_row=lambda e, sel: _format_session_row(e, sel, now),
        header="Sessions (updated_at desc)",
    )
    return selected.thread_id if selected else None
