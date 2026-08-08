"""_run_turn 把 parse_attachments 的结果传给 run_turn(attachments=)。"""
import pytest
from types import SimpleNamespace
from agent_lg.tui.app import AgentTuiApp
from agent_lg.tui.runtime import build_tui_runtime
from agent_lg.config.settings import Settings
from langchain_core.language_models.fake_chat_models import FakeListChatModel


def _settings():
    return Settings(_env_file=None, llm_api_key="k", llm_model_id="fake",
                    llm_api_provider="openai", mcp_enabled=False, archive_enabled=False)


@pytest.mark.asyncio
async def test_attachments_passed_to_run_turn(monkeypatch, tmp_path):
    seen = {}
    async def _fake_run_turn(app, text, **kw):
        seen["attachments"] = kw.get("attachments")
        seen["text"] = text
        yield {"event": "on_chat_model_start", "data": {}}
        yield {"event": "on_chat_model_end", "data": {"output": None}}
    monkeypatch.setattr("agent_lg.tui.app.run_turn", _fake_run_turn)
    # 造一张假图触发 parse_attachments
    img = tmp_path / "a.png"; img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
    rt = await build_tui_runtime(_settings(), llm=FakeListChatModel(responses=["x"]))
    app = AgentTuiApp(rt)
    async with app.run_test() as pilot:
        app.query_one("#prompt").value = f"看图 @{img}"
        await pilot.press("enter"); await pilot.pause()
        for _ in range(20):
            if "attachments" in seen: break
            await pilot.pause(0.05)
        assert "attachments" in seen
        # 图被解析成 FilePart 传下去(非 None),纯文本剥掉 @token
        assert seen["attachments"] is not None
