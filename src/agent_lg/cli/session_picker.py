"""交互式 session picker (prompt_toolkit Application)。

数据源: SessionIndexEntry 列表 (来自 archive/reader.list_sessions,已按
updated_at desc 排序)。

UI 骨架:
  ┌─ Sessions in <cwd> ─────────────────────────────────────┐
  │ ▸ 3h ago    23 msgs   设计 subagent 委派机制          │
  │   yesterday 47 msgs   Phase 2A MCP 集成               │
  │   ...                                                    │
  │                                                          │
  │ ↑↓ 选择   Enter 打开   Esc/q/Ctrl+C 取消                 │
  └──────────────────────────────────────────────────────────┘

Ctrl+C / Esc / q → 返 None;Enter → 返当前行 thread_id。
picker 视觉简洁不显 uuid,完整 uuid 由 --sessions 命令看。
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Sequence

from prompt_toolkit import Application
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import HSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl

from agent_lg.archive.index import SessionIndexEntry

logger = logging.getLogger(__name__)


def _relative_time(dt: datetime, now: datetime | None = None) -> str:
    """把 datetime 转成 '3h ago' / 'yesterday' / '3d ago' 或 绝对短日期。

    Args:
        dt: 目标时间 (tz-aware,archive 都用 UTC)。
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
    # 超过 7 天用绝对短日期 "May 30"
    return dt.strftime("%b %d").replace(" 0", " ")  # "Jul 09" → "Jul 9"


def _format_row(
    entry: SessionIndexEntry,
    selected: bool,
    now: datetime,
) -> tuple[str, str]:
    """构造 picker 一行的 (style_class, text)。

    格式: [▸ / 空] <rel_time width=10> <part_count width=8> <title>
    """
    cursor = "▸" if selected else " "
    rel = _relative_time(entry.updated_at, now=now).ljust(10)
    count = f"{entry.part_count} msgs".ljust(8)
    title = entry.title or "(untitled)"
    style = "class:picker.selected" if selected else "class:picker.row"
    return style, f"{cursor} {rel} {count} {title}\n"


async def pick_session(entries: Sequence[SessionIndexEntry]) -> str | None:
    """交互式选 session,返 thread_id 或 None(用户取消)。

    调用方保证 entries 非空(空 archive 场景走 --sessions/-c 的兜底提示,不进 picker)。
    """
    if not entries:
        return None

    selected = [0]  # 用 list 包一层让闭包能改
    now = datetime.now(timezone.utc)

    def render() -> list[tuple[str, str]]:
        """render 主体,每次按键后 pt 自动重绘。"""
        header: list[tuple[str, str]] = [
            ("class:picker.header", "Sessions (updated_at desc)\n"),
            ("class:picker.header", "─" * 60 + "\n"),
        ]
        rows: list[tuple[str, str]] = [
            _format_row(e, selected=(i == selected[0]), now=now)
            for i, e in enumerate(entries)
        ]
        footer: list[tuple[str, str]] = [
            ("class:picker.header", "─" * 60 + "\n"),
            ("class:picker.help", "↑↓ 选择   Enter 打开   Esc/q/Ctrl+C 取消\n"),
        ]
        return header + rows + footer

    kb = KeyBindings()

    @kb.add("up")
    def _(event) -> None:
        selected[0] = max(0, selected[0] - 1)

    @kb.add("down")
    def _(event) -> None:
        selected[0] = min(len(entries) - 1, selected[0] + 1)

    @kb.add("enter")
    def _(event) -> None:
        event.app.exit(result=entries[selected[0]].thread_id)

    @kb.add("escape")
    @kb.add("q")
    @kb.add("c-c")
    def _(event) -> None:
        event.app.exit(result=None)

    app: Application[str | None] = Application(
        layout=Layout(HSplit([Window(FormattedTextControl(render))])),
        key_bindings=kb,
        full_screen=False,
    )
    return await app.run_async()
