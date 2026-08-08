"""tui 集成测试：真 build_react_graph + fake LLM + 真 TuiEventSink 跑一整轮。

只 mock LLM（项目允许边界）；图连线、run_turn、事件流、widget 都是真的。
"""

import pytest
from langchain_core.messages import AIMessage, ToolCall as LCToolCall
from langchain_core.tools import tool as lc_tool
from textual.containers import VerticalScroll
from textual.widgets import Markdown

from agent_lg.config.settings import Settings
from agent_lg.tools.wrap import wrap_tool
from agent_lg.tui.app import AgentTuiApp
from agent_lg.tui.runtime import build_tui_runtime
from agent_lg.tui.widgets import ToolCallLine, UserMessage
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


@pytest.mark.asyncio
async def test_wrap_tool_double_emit_renders_single_tool_call_line():
    """真实 build_react_graph + wrap_tool 路径：1 次工具调用 → 恰好 1 个 ToolCallLine。

    wrap_tool._runner 调 t.ainvoke 产生两个 on_tool_end 事件（双发）。
    TuiEventSink 的 parent_ids 去重应把双发折叠为 1 个 ToolCallLine。
    这是对 real graph path 的端对端验证（plain tool / output=str 双发形态）。
    """
    from uuid import uuid4

    from langgraph.checkpoint.memory import MemorySaver

    from agent_lg.graphs.react import build_react_graph
    from agent_lg.graphs.state import initial_react_state
    from agent_lg.media.blob import FileBlobStore
    from agent_lg.runtime.checkpoint import make_repl_serde
    from agent_lg.tui.runtime import TuiRuntime
    from agent_lg.runtime.recursion import RuntimeRecursionConfig
    from agent_lg.archive.store import NullSessionStore

    @lc_tool
    def read_file(path: str) -> str:
        """Read a file."""
        return f"Contents of {path}"

    wrapped = wrap_tool(read_file, timeout=30.0)

    ai_with_tool = AIMessage(
        content="",
        tool_calls=[LCToolCall(name="read_file", args={"path": "/tmp/test.txt"}, id="call_abc")],
    )
    ai_final = AIMessage(content="完成。")
    fake_llm = FakeChatModelWithTools(responses=[ai_with_tool, ai_final])

    settings = _settings()
    graph = build_react_graph(
        fake_llm,
        [wrapped],
        checkpointer=MemorySaver(serde=make_repl_serde()),
    )
    import tempfile, os as _os
    with tempfile.TemporaryDirectory() as tmp:
        rt = TuiRuntime(
            app=graph,
            thread_id=uuid4().hex,
            settings=settings,
            blob_store=FileBlobStore(_os.path.join(tmp, "blobs")),
            llm=fake_llm,
            session_store=NullSessionStore(),
            recursion_config=RuntimeRecursionConfig.from_settings(settings),
            system_prompt_text="",
            tools_schema_text=None,
        )
        app = AgentTuiApp(rt)
        async with app.run_test() as pilot:
            await pilot.press(*"read")
            await pilot.press("enter")
            await pilot.pause()
            # 等 turn 跑完
            for _ in range(60):
                if app._token is None:
                    break
                await pilot.pause(0.05)
            log = app.query_one("#log", VerticalScroll)
            tool_lines = log.query(ToolCallLine)
            assert len(tool_lines) == 1, (
                f"wrap_tool 双发去重失败：期望 1 个 ToolCallLine，实际得到 {len(tool_lines)} 个"
            )
            assert "read_file" in str(tool_lines.first().render())


@pytest.mark.asyncio
async def test_injected_tool_call_id_double_emit_renders_single_line():
    """真实 build_react_graph + wrap_tool + InjectedToolCallId 工具路径：1 行。

    spawn_subagent 等 InjectedToolCallId 工具的内外层 on_tool_end 均为 ToolMessage，
    旧 isinstance(output, ToolMessage) 修复对此无效。
    parent_ids 方案正确折叠为 1 个 ToolCallLine。
    """
    from typing import Annotated
    from uuid import uuid4

    from langgraph.checkpoint.memory import MemorySaver
    from langchain_core.tools import InjectedToolCallId

    from agent_lg.graphs.react import build_react_graph
    from agent_lg.media.blob import FileBlobStore
    from agent_lg.runtime.checkpoint import make_repl_serde
    from agent_lg.tui.runtime import TuiRuntime
    from agent_lg.runtime.recursion import RuntimeRecursionConfig
    from agent_lg.archive.store import NullSessionStore

    @lc_tool("spawn_subagent", description="Spawn a subagent")
    async def spawn_subagent_sim(
        agent_name: str,
        prompt: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> str:
        """Simulated InjectedToolCallId tool."""
        return f"Completed: {prompt[:20]}"

    wrapped = wrap_tool(spawn_subagent_sim, timeout=30.0)

    ai_with_tool = AIMessage(
        content="",
        tool_calls=[LCToolCall(
            name="spawn_subagent",
            args={"agent_name": "researcher", "prompt": "do research"},
            id="call_sa_abc",
        )],
    )
    ai_final = AIMessage(content="完成。")
    fake_llm = FakeChatModelWithTools(responses=[ai_with_tool, ai_final])

    settings = _settings()
    graph = build_react_graph(
        fake_llm,
        [wrapped],
        checkpointer=MemorySaver(serde=make_repl_serde()),
    )
    import tempfile, os as _os
    with tempfile.TemporaryDirectory() as tmp:
        rt = TuiRuntime(
            app=graph,
            thread_id=uuid4().hex,
            settings=settings,
            blob_store=FileBlobStore(_os.path.join(tmp, "blobs")),
            llm=fake_llm,
            session_store=NullSessionStore(),
            recursion_config=RuntimeRecursionConfig.from_settings(settings),
            system_prompt_text="",
            tools_schema_text=None,
        )
        app = AgentTuiApp(rt)
        async with app.run_test() as pilot:
            await pilot.press(*"go")
            await pilot.press("enter")
            await pilot.pause()
            for _ in range(60):
                if app._token is None:
                    break
                await pilot.pause(0.05)
            log = app.query_one("#log", VerticalScroll)
            tool_lines = log.query(ToolCallLine)
            assert len(tool_lines) == 1, (
                f"InjectedToolCallId 工具双发去重失败（parent_ids 方案）："
                f"期望 1 个 ToolCallLine，实际得到 {len(tool_lines)} 个"
            )
            assert "spawn_subagent" in str(tool_lines.first().render())
