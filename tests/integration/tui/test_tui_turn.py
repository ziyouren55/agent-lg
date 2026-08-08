"""tui 集成测试：真 build_react_graph + fake LLM + 真 TuiEventSink 跑一整轮。

只 mock LLM（项目允许边界）；图连线、run_turn、事件流、widget 都是真的。
"""

import pytest
from langchain_core.messages import AIMessage
from textual.containers import VerticalScroll
from textual.widgets import Markdown

from agent_lg.config.settings import Settings
from agent_lg.tui.app import AgentTuiApp
from agent_lg.tui.runtime import build_tui_runtime
from agent_lg.tui.widgets import UserMessage
from tests.unit.graphs._fakes import FakeChatModelWithTools


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key="test-key",
        llm_model_id="fake",
        llm_api_provider="openai",
        mcp_enabled=False,
        archive_enabled=False,
    )


@pytest.mark.asyncio
async def test_full_turn_streams_answer():
    # FakeChatModelWithTools: bind_tools は no-op → build_react_graph と互換
    fake = FakeChatModelWithTools(responses=[AIMessage(content="这是**回答**。")])
    rt = await build_tui_runtime(_settings(), llm=fake)
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        await pilot.press(*"hi")
        await pilot.press("enter")
        # 等 turn 跑完（worker 结束）
        await pilot.pause()
        for _ in range(50):
            if app._token is None and app.query(Markdown):
                break
            await pilot.pause(0.05)
        log = app.query_one("#log", VerticalScroll)
        assert len(log.query(UserMessage)) == 1
        # 至少挂了一个 Markdown（答案流）
        assert len(log.query(Markdown)) >= 1
