"""补偿去重集成测:_write_compensation 经两个 _emit_* 的 round-trip。

守 fake-test-audit 红线:不 mock checkpointer(真 InMemorySaver)。重点补
recursion 侧 orphan ToolResult status='error' 的断言 —— 现有 recursion 测
只断合成事件,不断 orphan status(cancel 侧已由 test_turn_cancel_compensation
的 test_orphan_tool_call_paired_on_cancel 覆盖 status='cancelled')。

去重后两处 status/文案差异必须保留:cancel=cancelled/英文 marker,
recursion=error/中文。此测双向钉死,漂移即红。
"""
from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph

from agent_lg.graphs.state import ReactState
from agent_lg.runtime.turn import (
    _emit_cancel_compensation,
    _emit_recursion_compensation,
    _recursion_limit_text,
)
from agent_lg.transcript import (
    AssistantText,
    Cancelled,
    ToolCall,
    ToolResult,
    TurnEnd,
    UserText,
)


class _NullWriter:
    """archive 旁路替身:append_diff no-op(本测只验 checkpoint state,不验 archive）。"""

    def append_diff(self, transcript: Any) -> None:  # noqa: ARG002
        return


async def _make_app_with_checkpoint(thread_id: str) -> tuple[Any, dict[str, Any]]:
    """最小图 + 真 InMemorySaver。先 ainvoke 跑一次确保 checkpoint 存在且
    last-seen 节点明确(规避 LangGraph InvalidUpdateError: Ambiguous update)。
    返回 (app, config)。
    """
    def _noop(state: ReactState) -> dict:  # noqa: ARG001
        return {}

    builder = StateGraph(ReactState)
    builder.add_node("noop", _noop)
    builder.add_edge(START, "noop")
    app = builder.compile(checkpointer=InMemorySaver())
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    # 跑一次让 checkpoint 存在且 last-seen=noop
    await app.ainvoke({"transcript": [UserText(content="q")]}, config=config)
    return app, config


@pytest.mark.asyncio
async def test_cancel_compensation_status_and_parts():
    """cancel:orphan ToolResult status='cancelled' + content=英文 marker;
    尾部 [Cancelled(reason), TurnEnd(reason='cancelled')]。"""
    app, config = await _make_app_with_checkpoint("comp-dedup-cancel-1")
    orphan = ToolCall(tool_call_id="o1", tool_name="t", args={})
    # 追加孤儿 ToolCall,as_node="noop" 消歧义
    await app.aupdate_state(config, {"transcript": [orphan]}, as_node="noop")

    await _emit_cancel_compensation(
        app, config, _NullWriter(), reason="user_interrupt"
    )

    values = (await app.aget_state(config)).values
    transcript = values["transcript"]
    results = [p for p in transcript if isinstance(p, ToolResult) and p.tool_call_id == "o1"]
    assert len(results) == 1
    assert results[0].status == "cancelled"
    assert results[0].content == "[Tool execution was interrupted by user]"
    assert any(isinstance(p, Cancelled) and p.reason == "user_interrupt" for p in transcript)
    assert any(isinstance(p, TurnEnd) and p.reason == "cancelled" for p in transcript)


@pytest.mark.asyncio
async def test_recursion_compensation_status_parts_and_event():
    """recursion:orphan ToolResult status='error' + content=中文;尾部
    [AssistantText(friendly), TurnEnd(reason='recursion_limit')];返回合成事件。"""
    app, config = await _make_app_with_checkpoint("comp-dedup-recursion-1")
    orphan = ToolCall(tool_call_id="o2", tool_name="t", args={})
    await app.aupdate_state(config, {"transcript": [orphan]}, as_node="noop")

    event = await _emit_recursion_compensation(
        app, config, _NullWriter(),
        thread_id="comp-dedup-recursion-1",
        reason="grants_exhausted",
        step=7,
        soft_limit=20,
    )

    values = (await app.aget_state(config)).values
    transcript = values["transcript"]
    results = [p for p in transcript if isinstance(p, ToolResult) and p.tool_call_id == "o2"]
    assert len(results) == 1
    assert results[0].status == "error"
    assert results[0].content == "[工具调用未执行：本轮被中止]"
    expected = _recursion_limit_text(20)
    assert any(isinstance(p, AssistantText) and p.content == expected for p in transcript)
    assert any(isinstance(p, TurnEnd) and p.reason == "recursion_limit" for p in transcript)
    # 合成事件保真
    assert event["event"] == "on_recursion_limit"
    assert event["data"]["content"] == expected
    assert event["data"]["reason"] == "grants_exhausted"
    assert event["data"]["step"] == 7


@pytest.mark.asyncio
async def test_recursion_compensation_thread_none_skips_parts_returns_event():
    """recursion 独有逻辑:thread_id is None → 不写补偿 Parts,但仍返回合成事件。"""
    app, config = await _make_app_with_checkpoint("comp-dedup-none-1")
    before = (await app.aget_state(config)).values["transcript"]

    event = await _emit_recursion_compensation(
        app, config, _NullWriter(),
        thread_id=None,
        reason="hard_ceiling",
        step=0,
        soft_limit=20,
    )

    after = (await app.aget_state(config)).values["transcript"]
    assert after == before  # 未写补偿 Parts
    assert event["event"] == "on_recursion_limit"
    assert event["data"]["reason"] == "hard_ceiling"
