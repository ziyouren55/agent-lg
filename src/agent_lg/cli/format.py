"""CLI 显示格式化工具(纯函数,零 domain)。"""
from __future__ import annotations

from datetime import datetime, timezone


def relative_time(dt: datetime, now: datetime | None = None) -> str:
    """把 datetime 转成 '3h ago' / 'yesterday' / '3d ago' 或绝对短日期 'Jul 9'。

    Args:
        dt: 目标时间(tz-aware,archive 都用 UTC)。
        now: 参考时间,默认 datetime.now(timezone.utc);测试注入用。
    """
    now = now or datetime.now(timezone.utc)
    delta = now - dt

    if delta.total_seconds() < 60:
        return "just now"
    if delta.total_seconds() < 3600:
        return f"{int(delta.total_seconds() // 60)}m ago"
    if delta.total_seconds() < 86400:
        return f"{int(delta.total_seconds() // 3600)}h ago"
    if delta.days == 1:
        return "yesterday"
    if delta.days < 7:
        return f"{delta.days}d ago"
    # 超过 7 天用绝对短日期 "Jul 9"
    return dt.strftime("%b %d").replace(" 0", " ")  # "Jul 09" → "Jul 9"
