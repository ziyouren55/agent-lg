"""cli/format.py 纯时间格式化单测。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from agent_lg.cli.format import relative_time


NOW = datetime(2026, 7, 9, 12, 0, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "delta, expected",
    [
        (timedelta(seconds=30), "just now"),
        (timedelta(minutes=5), "5m ago"),
        (timedelta(hours=3), "3h ago"),
        (timedelta(days=1), "yesterday"),
        (timedelta(days=3), "3d ago"),
        (timedelta(days=10), "abs"),  # 相对超过 7 天 → 绝对短日期
    ],
)
def test_relative_time_formats(delta: timedelta, expected: str) -> None:
    dt = NOW - delta
    result = relative_time(dt, now=NOW)
    if expected == "abs":
        # 精确匹配"月 日"格式,不硬绑月份缩写
        assert result == dt.strftime("%b %-d") or result == dt.strftime("%b %d")
    else:
        assert result == expected
