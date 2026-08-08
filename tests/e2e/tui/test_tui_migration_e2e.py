"""tui 能力迁移 E2E：slash + 一轮对话流式（App.run_test()+Pilot 驱动）。

红线：
  - E2E 门控：E2E=true 才跑（skipif）
  - 缺 LLM_API_KEY → xfail(strict=True)，不静默 skip
"""

import os

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Markdown

from agent_lg.config.settings import get_settings
from agent_lg.tui.app import AgentTuiApp
from agent_lg.tui.runtime import build_tui_runtime

pytestmark = pytest.mark.e2e

_HAS_KEY = bool(os.getenv("LLM_API_KEY"))


@pytest.mark.skipif(os.getenv("E2E") != "true", reason="E2E 门控")
@pytest.mark.xfail(not _HAS_KEY, reason="缺 LLM_API_KEY", strict=True)
@pytest.mark.asyncio
async def test_e2e_slash_and_stream():
    rt = await build_tui_runtime(get_settings())
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        app.query_one("#prompt").value = "/help"
        await pilot.press("enter"); await pilot.pause()
        app.query_one("#prompt").value = "say hi"
        await pilot.press("enter")
        log = app.query_one("#log", VerticalScroll)
        for _ in range(200):
            if app._token is None and log.query(Markdown): break
            await pilot.pause(0.1)
        assert len(log.query(Markdown)) >= 1
