"""ResumeModal 单测：选择 → dismiss(thread_id)；escape → dismiss(None)；空列表可退。

被测契约 = 列表渲染 + 选择→dismiss 映射，不 mock。宿主 App push_screen 读 dismiss 值。
"""
from datetime import datetime, timezone

import pytest
from textual.app import App

from agent_lg.archive.index import SessionIndexEntry
from agent_lg.tui.resume_modal import ResumeModal


def _entry(tid: str, title: str) -> SessionIndexEntry:
    now = datetime(2026, 8, 9, 12, 0, 0, tzinfo=timezone.utc)
    return SessionIndexEntry(
        thread_id=tid, created_at=now, updated_at=now,
        title=title, part_count=3, last_part_id="p1",
    )


class _Host(App):
    def __init__(self, entries) -> None:
        super().__init__()
        self._entries = entries
        self.result = "UNSET"

    def show(self) -> None:
        def _cb(picked):
            self.result = picked
        self.push_screen(ResumeModal(self._entries), callback=_cb)


@pytest.mark.asyncio
async def test_select_dismisses_thread_id():
    entries = [_entry("aaa11111", "first"), _entry("bbb22222", "second")]
    app = _Host(entries)
    async with app.run_test() as pilot:
        app.call_after_refresh(app.show)
        await pilot.pause()
        assert isinstance(app.screen, ResumeModal)
        # 选第一项（OptionList 默认高亮首项）→ 回车
        await pilot.press("enter")
        await pilot.pause()
        assert app.result == "aaa11111"


@pytest.mark.asyncio
async def test_escape_dismisses_none():
    app = _Host([_entry("aaa11111", "first")])
    async with app.run_test() as pilot:
        app.call_after_refresh(app.show)
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert app.result is None


@pytest.mark.asyncio
async def test_empty_entries_shows_notice_and_escapes():
    app = _Host([])
    async with app.run_test() as pilot:
        app.call_after_refresh(app.show)
        await pilot.pause()
        assert isinstance(app.screen, ResumeModal)
        # 空列表：无可选项，escape 退出 → None
        await pilot.press("escape")
        await pilot.pause()
        assert app.result is None
