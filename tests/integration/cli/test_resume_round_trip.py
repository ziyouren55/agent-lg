"""集成测:全新 REPL 跑几轮 → 关闭 → resume 同 thread_id → 继续对话。

真跑 build_react_graph + InMemorySaver + ArchiveWriter,只 mock LLM。
使用项目已有的 FakeChatModelWithTools,满足 build_react_graph 对
BaseChatModel 的接口要求(bind_tools / ainvoke / with_config 等)。
"""
from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.archive.reader import load_session
from agent_lg.archive.store import JsonlSessionStore
from agent_lg.archive.writer import ArchiveWriter
from agent_lg.cli.resume import (
    apply_to_checkpointer,
    resolve_by_prefix,
)
from agent_lg.graphs.react import build_react_graph
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.transcript import AssistantText, UserText
from tests.unit.graphs._fakes import FakeChatModelWithTools


@pytest.mark.asyncio
async def test_resume_round_trip_preserves_transcript(tmp_path: Path) -> None:
    """写 archive → resume → 验证 checkpointer state.transcript 完整。"""
    thread_id = "roundtrip" + "0" * 22
    archive_dir = tmp_path / "archive"
    session_store = JsonlSessionStore(archive_dir)

    # 第 1 阶段:seed archive(模拟第一次 REPL session)
    writer = ArchiveWriter(thread_id=thread_id, archive_dir=archive_dir)
    seed_parts = [
        UserText(content="第一轮"),
        AssistantText(content="回复 1"),
        UserText(content="第二轮"),
        AssistantText(content="回复 2"),
    ]
    writer.ensure_session(initial_user_input=seed_parts[0].content)
    writer.append_new(seed_parts)

    # 第 2 阶段:resume 一次(用 resolve_by_prefix)
    loaded = resolve_by_prefix(session_store, thread_id[:8])
    try:
        assert loaded.thread_id == thread_id
        assert loaded.parts == seed_parts

        # 第 3 阶段:build 全新 graph + 灌 checkpointer + 验证 state
        # 使用项目已有的 FakeChatModelWithTools,复用已有接口满足度
        fake_llm = FakeChatModelWithTools(responses=[AIMessage(content="fake reply")])
        checkpointer = InMemorySaver(serde=make_repl_serde())
        app = build_react_graph(
            llm=fake_llm,
            tools=[],
            checkpointer=checkpointer,
        )
        config = {"configurable": {"thread_id": thread_id}}
        await apply_to_checkpointer(app, loaded, config)

        # 从 checkpointer 拉 state,验证 transcript 完整
        snapshot = await app.aget_state(config)
        assert snapshot.values["transcript"] == seed_parts
        assert snapshot.values["reflection_count"] == 0
        assert snapshot.values["compact_failure_streak"] == 0
    finally:
        loaded.lock_stack.close()


@pytest.mark.asyncio
async def test_resume_round_trip_new_turn_extends_archive(tmp_path: Path) -> None:
    """resume 后跑新一轮 → archive 应能续写(ensure_session 幂等接续水位)。"""
    thread_id = "extend" + "0" * 26
    archive_dir = tmp_path / "archive"
    session_store = JsonlSessionStore(archive_dir)

    # seed 阶段
    writer1 = ArchiveWriter(thread_id=thread_id, archive_dir=archive_dir)
    writer1.ensure_session(initial_user_input="hi")
    writer1.append_new([UserText(content="hi"), AssistantText(content="hello")])

    # resume 后再 append(模拟 resume 后跑新 turn)
    loaded = resolve_by_prefix(session_store, thread_id[:8])
    try:
        writer2 = ArchiveWriter(thread_id=thread_id, archive_dir=archive_dir)
        writer2.ensure_session(initial_user_input="")  # 幂等接续
        writer2.append_new([UserText(content="第二轮"), AssistantText(content="回复")])

        # 验证 archive 应有 4 条 part(2 seed + 2 new)
        transcript = load_session(archive_dir, thread_id)
        assert len(transcript.parts) == 4
        assert transcript.parts[0].content == "hi"
        assert transcript.parts[2].content == "第二轮"
    finally:
        loaded.lock_stack.close()
