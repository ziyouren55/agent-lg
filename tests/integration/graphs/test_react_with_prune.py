"""mock LLM 跑真实 ReAct 图，验证 prune 在多 user turn 场景下行为正确。

不连真模型；用 FakeMessagesListChatModel 直接返回预设 AIMessage 序列
（无 tool_call 即收尾）。验证：
- 多 turn 累积后，喂给 LLM 的 messages 的 ToolMessage（老 turn 的）被截断
- state["messages"] 完整无损
- state["prune_events"] 累积正确次数

Step 5 起：read 路径切到 transcript，所以多 turn 测要在 transcript 上构造
历史（messages 仍写但已不影响 LLM 输入）。
"""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.graphs import build_react_graph
from agent_lg.graphs.state import initial_react_state
from agent_lg.transcript import ToolCall, ToolResult, UserText


class _RecordingFake(FakeMessagesListChatModel):
    """记录每次 ainvoke 的入参 messages，供测试断言。"""

    captured_inputs: list = []

    def bind_tools(self, *args, **kwargs):  # type: ignore[override]
        return self

    async def ainvoke(self, input, config=None, **kwargs):  # type: ignore[override]
        type(self).captured_inputs.append(list(input))
        return await super().ainvoke(input, config=config, **kwargs)


@pytest.mark.asyncio
async def test_multi_turn_prune_truncates_old_tool_messages(monkeypatch) -> None:
    """5 个 user turn，模型每次直接答（无 tool_call），第 5 turn 进 LLM 时
    第 1 turn 的 ToolMessage 应被截断。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("PRUNE_KEEP_TURNS", "2")
    monkeypatch.setenv("PRUNE_TOOL_OUTPUT_MAX_CHARS", "100")
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    _RecordingFake.captured_inputs = []
    fake = _RecordingFake(
        responses=[AIMessage(content=f"reply {i}") for i in range(5)]
    )

    checkpointer = InMemorySaver()
    app = build_react_graph(llm=fake, tools=[], checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "test"}, "recursion_limit": 100}

    long_content = "X" * 500
    initial = initial_react_state("q1")
    # 同时给 messages 和 transcript 注入"前置工具调用"历史，让 derive_for_llm
    # 看到 ToolMessage 进入 prune 路径。
    initial["messages"].extend(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {},
                        "id": "c1",
                        "type": "tool_call",
                    }
                ],
            ),
            ToolMessage(content=long_content, name="read_file", tool_call_id="c1"),
        ]
    )
    initial["transcript"].extend(
        [
            ToolCall(tool_call_id="c1", tool_name="read_file", args={}),
            ToolResult(
                tool_call_id="c1",
                tool_name="read_file",
                content=long_content,
                status="ok",
            ),
        ]
    )
    async for _ in app.astream_events(initial, config=config, version="v2"):
        pass

    for turn_idx in range(2, 6):
        inp = {
            "messages": [HumanMessage(content=f"q{turn_idx}")],
            "transcript": [UserText(content=f"q{turn_idx}")],
            "reflection_count": 0,
            "reflection_events": [],
            "prune_events": [],
        }
        async for _ in app.astream_events(inp, config=config, version="v2"):
            pass

    last_input = _RecordingFake.captured_inputs[-1]
    truncated = next(
        (
            m
            for m in last_input
            if isinstance(m, ToolMessage) and m.tool_call_id == "c1"
        ),
        None,
    )
    assert truncated is not None
    assert "[truncated, original 500 chars]" in truncated.content
    assert len(truncated.content) < 500

    state_snapshot = await app.aget_state(config)
    state_msgs = state_snapshot.values["messages"]
    original_tool = next(
        (
            m
            for m in state_msgs
            if isinstance(m, ToolMessage) and m.tool_call_id == "c1"
        ),
        None,
    )
    assert original_tool is not None
    assert original_tool.content == long_content

    assert len(state_snapshot.values.get("prune_events", [])) >= 1
