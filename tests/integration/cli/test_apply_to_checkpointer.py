"""apply_to_checkpointer 集成测:真 InMemorySaver round-trip,守"灌进去的 state 完整"契约。

不 mock checkpointer —— 被测契约正是"aupdate_state 后 state 的 non-transcript
字段齐全且归零、transcript == loaded.parts"(对齐 fake-test-audit 红线)。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent_lg.cli.resume import apply_to_checkpointer
from agent_lg.context.assembly import base_state_fields
from agent_lg.transcript import UserText


@pytest.mark.asyncio
async def test_apply_to_checkpointer_seeds_full_state(tmp_path):
    """灌一个 loaded → checkpointer state:transcript == loaded.parts,
    non-transcript 字段 == base_state_fields()。"""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import StateGraph, START

    from agent_lg.graphs.state import ReactState

    # 造一个最小可 aupdate_state 的编译图(真 InMemorySaver,不 mock)
    def _noop(state: ReactState) -> dict:
        return {}

    builder = StateGraph(ReactState)
    builder.add_node("noop", _noop)
    builder.add_edge(START, "noop")
    app = builder.compile(checkpointer=InMemorySaver())

    parts = [UserText(content="resumed conversation")]
    loaded = SimpleNamespace(parts=parts)
    config = {"configurable": {"thread_id": "t-resume-1"}}

    await apply_to_checkpointer(app, loaded, config)

    snapshot = await app.aget_state(config)
    values = snapshot.values
    # transcript 灌入
    assert values["transcript"] == parts
    # non-transcript 字段来自单一权威、逐字段相等
    for key, expected in base_state_fields().items():
        assert values[key] == expected
