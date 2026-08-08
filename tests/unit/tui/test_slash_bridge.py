"""_TuiSlashConsole 适配器:rich renderable → 会话区 widget(不打 stdout)。"""
import pytest
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Static

from agent_lg.tui.slash_bridge import _TuiSlashConsole


class _H(App):
    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="log")


@pytest.mark.asyncio
async def test_print_mounts_widget():
    app = _H()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        con = _TuiSlashConsole(log)
        con.print("[bold]hello[/bold]")
        await pilot.pause()
        assert len(log.query(Static)) >= 1
        assert "hello" in " ".join(str(w.render()) for w in log.query(Static))


@pytest.mark.asyncio
async def test_print_exception_mounts_traceback():
    app = _H()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        con = _TuiSlashConsole(log)
        try:
            raise ValueError("boom")
        except ValueError:
            con.print_exception()
        await pilot.pause()
        texts = " ".join(str(w.render()) for w in log.query(Static))
        assert "boom" in texts or "ValueError" in texts
