"""会话区 widget 测试：UserMessage / ToolCallLine 挂载后内容正确。"""

import pytest
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll

from agent_lg.tui.widgets import ToolCallLine, UserMessage


class _Harness(App):
    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="log")


@pytest.mark.asyncio
async def test_user_message_renders_text():
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        w = UserMessage("跑一下测试")
        await log.mount(w)
        await pilot.pause()
        rendered = str(w.render())
        assert "跑一下测试" in rendered
        assert "›" in rendered  # 用户消息前缀标记


@pytest.mark.asyncio
async def test_tool_call_line_renders_name_and_summary():
    app = _Harness()
    async with app.run_test() as pilot:
        log = app.query_one("#log", VerticalScroll)
        w = ToolCallLine("read_file", "x/y.py")
        await log.mount(w)
        await pilot.pause()
        rendered = str(w.render())
        assert "read_file" in rendered
        assert "x/y.py" in rendered
        assert "▸" in rendered
