"""全迁移集成:真 build_tui_runtime(fake LLM) + slash + 流式一轮。

验证两条路径同时工作：
1. /help 走 slash dispatch → 命令列表输出到 #log
2. 普通消息 → run_turn → Markdown widget 挂入 #log
"""

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Markdown, Static

from agent_lg.config.settings import Settings
from agent_lg.tui.app import AgentTuiApp
from agent_lg.tui.runtime import build_tui_runtime

# FakeChatModelWithTools: bind_tools は no-op — build_react_graph と互換
from tests.unit.graphs._fakes import FakeChatModelWithTools


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key="k",
        llm_model_id="fake",
        llm_api_provider="openai",
        mcp_enabled=False,
        archive_enabled=False,
    )


@pytest.mark.asyncio
async def test_slash_then_chat() -> None:
    """完整迁移集成：/help slash + 普通 chat 流式各跑一轮。"""
    from langchain_core.messages import AIMessage

    fake = FakeChatModelWithTools(responses=[AIMessage(content="**答**")])
    rt = await build_tui_runtime(_settings(), llm=fake)
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        # ── /help slash: 输出命令列表 ─────────────────────────────────────
        app.query_one("#prompt").value = "/help"
        await pilot.press("enter")
        await pilot.pause()
        log = app.query_one("#log", VerticalScroll)
        # /help 走 slash.dispatch → _cmd_help → console.print("可用命令：...")
        # _TuiSlashConsole.print 把内容挂成 Static 子 widget
        statics = log.query(Static)
        assert any(
            "命令" in str(w.render()) or "help" in str(w.render()).lower()
            for w in statics
        ), f"找不到含'命令'/help 的 Static，已有 statics: {[str(w.render()) for w in statics]}"

        # ── 普通 chat 流式 turn ────────────────────────────────────────────
        app.query_one("#prompt").value = "hi"
        await pilot.press("enter")
        # 等 turn 跑完（最多 ~2.5s）
        for _ in range(50):
            if app._token is None and log.query(Markdown):
                break
            await pilot.pause(0.05)
        assert len(log.query(Markdown)) >= 1, "chat turn 没有挂出 Markdown widget"
