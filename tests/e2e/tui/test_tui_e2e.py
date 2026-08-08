"""tui E2E：真 LLM 跑一轮流式，App.run_test()+Pilot 驱动（Textual 官方 headless）。

红线3：缺 key 用 xfail(strict=True)，不静默 skip。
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


@pytest.mark.skipif(os.getenv("E2E") != "true", reason="E2E 门控：E2E=true 才跑")
@pytest.mark.xfail(not _HAS_KEY, reason="缺 LLM_API_KEY", strict=True)
@pytest.mark.asyncio
async def test_e2e_real_llm_streams():
    rt = await build_tui_runtime(get_settings())
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        await pilot.press(*"say hi in one word")
        await pilot.press("enter")
        for _ in range(200):
            if app._token is None and app.query(Markdown):
                break
            await pilot.pause(0.1)
        log = app.query_one("#log", VerticalScroll)
        assert len(log.query(Markdown)) >= 1
        md = log.query(Markdown).first()
        # 答案非空（流式真的写进去了）—— Markdown widget 内容存在 _markdown
        assert md._markdown.strip() != ""
