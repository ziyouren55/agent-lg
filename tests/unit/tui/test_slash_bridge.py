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


@pytest.mark.asyncio
async def test_print_malformed_markup_does_not_crash():
    """回归：动态文本插进 markup 后含非法 [ ]（grep/read 出错的异常消息、
    含 [str]/[/dim] 的文件内容）不能让 Static 渲染期抛 MarkupError 崩会话区。

    根因：调用方 f"[red]{exc}[/red]" 里 exc 含未配对方括号 → 非法 markup。
    修复：_TuiSlashConsole.print eagerly 校验，非法则整串 escape 兜底。
    """
    app = _H()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        con = _TuiSlashConsole(log)
        # 模拟 grep/read 报错：异常文本含未配对/非法 markup 元字符
        con.print("[red]slash 错误：results[str] = [] 未闭合 [/dim] 片段[/red]")
        await pilot.pause()
        statics = log.query(Static)
        assert len(statics) >= 1
        # 关键：强制渲染每个 Static（markup 在渲染期解析）——不抛 MarkupError
        rendered = " ".join(str(w.render()) for w in statics)
        # 内容仍可见（escape 兜底后原文保留，方括号以字面呈现）
        assert "results" in rendered and "未闭合" in rendered


@pytest.mark.asyncio
async def test_print_valid_markup_still_decorates():
    """合法 markup 仍正常解析（escape 兜底只在非法时触发，不误伤装饰）。"""
    app = _H()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        con = _TuiSlashConsole(log)
        con.print("[red]resume 失败[/red] 普通文本")
        await pilot.pause()
        rendered = " ".join(str(w.render()) for w in log.query(Static))
        assert "resume 失败" in rendered and "普通文本" in rendered
