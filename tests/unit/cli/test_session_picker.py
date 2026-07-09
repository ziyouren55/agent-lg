"""session_picker 辅助函数单测。

picker UI 交互(pt Application)本身走手工验证 + 集成测,单测只覆盖
辅助函数的纯逻辑(时间格式化 / 行渲染)。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from agent_lg.cli.session_picker import _format_row, _relative_time


NOW = datetime(2026, 7, 9, 12, 0, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "delta, expected",
    [
        (timedelta(seconds=30), "just now"),
        (timedelta(minutes=5), "5m ago"),
        (timedelta(hours=3), "3h ago"),
        (timedelta(days=1), "yesterday"),
        (timedelta(days=3), "3d ago"),
        (timedelta(days=10), "May 30"),  # 相对超过 7 天 → 绝对短日期
    ],
)
def test_relative_time_formats(delta: timedelta, expected: str) -> None:
    dt = NOW - delta
    result = _relative_time(dt, now=NOW)
    if expected == "May 30":
        # 精确匹配"月 日"格式,不硬绑月份缩写
        assert result == dt.strftime("%b %-d") or result == dt.strftime("%b %d")
    else:
        assert result == expected


def test_format_row_selected_shows_cursor() -> None:
    entry = _make_entry("a" * 32, title="设计 subagent", part_count=23)
    style, text = _format_row(entry, selected=True, now=NOW)
    assert style == "class:picker.selected"
    assert text.startswith("▸ ")
    assert "23 msgs" in text
    assert "设计 subagent" in text


def test_format_row_unselected_no_cursor() -> None:
    entry = _make_entry("b" * 32, title="", part_count=0)
    style, text = _format_row(entry, selected=False, now=NOW)
    assert style == "class:picker.row"
    assert text.startswith("  ")  # 无光标
    assert "(untitled)" in text  # 空 title 兜底


def test_format_row_uses_session_index_entry_fields() -> None:
    """要求 SessionIndexEntry 必填字段都能被 format 消化。"""
    from agent_lg.archive.index import SessionIndexEntry as SIE
    entry = SIE(
        thread_id="c" * 32,
        created_at=NOW,
        updated_at=NOW,
        title="t",
        part_count=1,
        last_part_id="p",
    )
    _format_row(entry, selected=True, now=NOW)  # 不抛就算过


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
