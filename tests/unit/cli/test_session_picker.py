"""session_picker 辅助函数单测。

picker UI 交互(pt Application)本身走手工验证,单测只覆盖行渲染纯逻辑。
relative_time 测已移到 test_format.py。
"""
from __future__ import annotations

from datetime import datetime, timezone

from agent_lg.cli.session_picker import _format_session_row


NOW = datetime(2026, 7, 9, 12, 0, 0, tzinfo=timezone.utc)


def test_format_session_row_selected_shows_cursor() -> None:
    entry = _make_entry("a" * 32, title="设计 subagent", part_count=23)
    style, text = _format_session_row(entry, True, NOW)
    assert style == "class:picker.selected"
    assert text.startswith("▸ ")
    assert "23 msgs" in text
    assert "设计 subagent" in text


def test_format_session_row_unselected_no_cursor() -> None:
    entry = _make_entry("b" * 32, title="", part_count=0)
    style, text = _format_session_row(entry, False, NOW)
    assert style == "class:picker.row"
    assert text.startswith("  ")  # 无光标
    assert "(untitled)" in text  # 空 title 兜底


def test_format_session_row_uses_all_fields() -> None:
    """SessionIndexEntry 必填字段都能被 format 消化。"""
    from agent_lg.archive.index import SessionIndexEntry
    entry = SessionIndexEntry(
        thread_id="c" * 32,
        created_at=NOW,
        updated_at=NOW,
        title="t",
        part_count=1,
        last_part_id="p",
    )
    _format_session_row(entry, True, NOW)  # 不抛就算过


# ---- helpers ----

def _make_entry(thread_id: str, *, title: str, part_count: int):
    from agent_lg.archive.index import SessionIndexEntry
    return SessionIndexEntry(
        thread_id=thread_id,
        created_at=NOW,
        updated_at=NOW,
        title=title,
        part_count=part_count,
        last_part_id="p1",
    )
