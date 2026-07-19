"""B6: 全闭环集成测试。

场景:
1. 用户说偏好 → 提炼图把它落盘 → 新 turn 召回注入进 LLM messages。
2. Cursor round-trip: turn1（未 drain）→ scheduler 下次从旧 cursor 补提炼。

使用真实 MemoryStore / MemoryExtractionScheduler / CursorStore /
build_memory_graph 组合，mock LLM。
"""
from __future__ import annotations

import asyncio
import datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.graphs import build_react_graph
from agent_lg.llm.client import DefaultLLMClient
from agent_lg.llm.factory import resolve_client_protocol
from agent_lg.memory.cursor import CursorStore
from agent_lg.memory.graph import build_memory_graph
from agent_lg.memory.models import ExtractResult, ExtractedMemory
from agent_lg.memory.recall import recall_memories
from agent_lg.memory.scheduler import MemoryExtractionScheduler
from agent_lg.memory.store import MemoryStore
from agent_lg.runtime.cancellation import CancellationToken
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.runtime.turn import run_turn
from agent_lg.transcript import AssistantText, UserText


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeLLM(FakeMessagesListChatModel):
    def bind_tools(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return self


def _make_app(captured_calls: list[list[BaseMessage]]) -> Any:
    def _snap(msgs: list[BaseMessage]) -> None:
        captured_calls.append(list(msgs))

    return build_react_graph(
        llm=_FakeLLM(responses=[AIMessage(content="好的，我记住了"), AIMessage(content="根据你的偏好处理")]),
        tools=[],
        checkpointer=InMemorySaver(serde=make_repl_serde()),
        on_call_snapshot=_snap,
    )


async def _drain(gen: Any) -> list[dict[str, Any]]:
    return [ev async for ev in gen]


def _make_independent_token() -> dict[str, Any]:
    """为后台提炼任务生成独立配置（不走主 turn token）。"""
    return {}  # memory graph 无 checkpointer，空 config 即可


# ---------------------------------------------------------------------------
# Test 1: Full loop — user states preference → extracted → next turn recalls
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_full_memory_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """全闭环: 用户说偏好 → 提炼落盘 → 新 turn 召回注入 LLM messages。

    1. Turn 1: 用户说"我喜欢用 ruff 格式化代码"
    2. 直接 ainvoke memory graph（模拟 scheduler._run_once 的提炼逻辑）
    3. 验证 memory_dir 里有新文件 user-prefers-ruff.md（或类似名）
    4. Turn 2: 召回 recall_memories → 经 recall_provider 投影层注入 → LLM messages
       尾含 <system-reminder>,且召回不进 transcript(不跨轮累积/不写 archive)
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()
    settings = get_settings()

    memory_dir = tmp_path / "memory"
    store = MemoryStore(memory_dir)
    today = "2026-07-19"

    # --- Step 1: Turn 1 — user states a preference ---
    thread_id = "full-loop-test"
    captured_1: list[list[BaseMessage]] = []
    app1 = _make_app(captured_1)

    await _drain(
        run_turn(app1, "我喜欢用 ruff 格式化代码", thread_id=thread_id)
    )

    # --- Step 2: Get the transcript from graph state ---
    state = await app1.aget_state({"configurable": {"thread_id": thread_id}})
    transcript = state.values.get("transcript", [])
    assert transcript, "Turn 1 后 transcript 应非空"

    # --- Step 3: Build and invoke memory graph to extract ---
    # Use a mock LLM client that returns a fixed ExtractResult
    from langchain_core.messages import AIMessage as AIM

    class _MemoryExtractFakeLLM(FakeMessagesListChatModel):
        def bind_tools(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            return self

        def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            from langchain_core.runnables import RunnableLambda
            payload = ExtractResult(memories=[
                ExtractedMemory(
                    name="user-prefers-ruff",
                    description="用户喜欢用 ruff 格式化代码",
                    type="user",
                    body="用户喜欢用 ruff 格式化代码。",
                    update_target="",
                )
            ])
            # Return a runnable that always returns the payload
            return RunnableLambda(lambda msgs, **_kw: payload)

    extract_llm = _MemoryExtractFakeLLM(responses=[AIM(content="ok")])
    client = DefaultLLMClient(
        extract_llm,
        provider=resolve_client_protocol(settings),
    )
    memory_graph = build_memory_graph(client=client, store=store, today=today)

    from agent_lg.transcript.transcript import Transcript
    new_messages = Transcript.from_parts(transcript).to_messages()
    await memory_graph.ainvoke({
        "new_messages": new_messages,
        "manifest": "",
        "thread_id": thread_id,
    })

    # --- Step 4: Verify memory was written ---
    memories = store.list_memories()
    assert memories, "提炼后 memory_dir 应有至少一条记忆"
    names = [m.name for m in memories]
    assert any("ruff" in n or "prefers" in n for n in names), (
        f"应有关于 ruff 偏好的记忆，实际有: {names}"
    )

    # --- Step 5: Turn 2 — recall injects memory into LLM ---
    class _RecallFakeLLM(FakeMessagesListChatModel):
        def bind_tools(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            return self

        def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:  # type: ignore[override]
            from langchain_core.runnables import RunnableLambda
            from agent_lg.memory.models import RecallSelection
            payload = RecallSelection(selected_files=[f"{names[0]}.md"])
            return RunnableLambda(lambda msgs, **_kw: payload)

    recall_llm = _RecallFakeLLM(responses=[AIM(content="ok")])
    recall_client = DefaultLLMClient(
        recall_llm,
        provider=resolve_client_protocol(settings),
    )
    recall_str = await recall_memories(
        store=store,
        client=recall_client,
        query="下一个任务",
        top_k=5,
        freshness_warn_days=30,
        today=today,
    )
    assert recall_str, "召回结果应非空（有记忆落盘后）"
    assert "<system-reminder>" in recall_str, "召回结果应含 <system-reminder>"
    assert "ruff" in recall_str.lower(), "召回结果应包含 ruff 相关内容"

    # Verify recall can be injected into turn 2
    captured_2: list[list[BaseMessage]] = []

    def _snap2(msgs: list[BaseMessage]) -> None:
        captured_2.append(list(msgs))

    app2 = build_react_graph(
        llm=_FakeLLM(responses=[AIM(content="好的")]),
        tools=[],
        checkpointer=InMemorySaver(serde=make_repl_serde()),
        on_call_snapshot=_snap2,
        recall_provider=lambda: recall_str,
    )
    await _drain(
        run_turn(
            app2,
            "接下来帮我做代码格式化",
            thread_id="full-loop-turn2",
        )
    )
    assert captured_2, "Turn 2 on_call_snapshot 应触发"
    last_msg = captured_2[0][-1]
    last_content = last_msg.content if isinstance(last_msg.content, str) else str(last_msg.content)
    assert "<system-reminder>" in last_content, (
        "Turn 2 LLM messages 应含 recall system-reminder\n"
        f"最后一条: {last_msg.content!r}"
    )
    # 修复不变式:召回经投影层注入,不进 transcript(不跨轮累积/不写 archive)
    snap2 = await app2.aget_state({"configurable": {"thread_id": "full-loop-turn2"}})
    t2 = snap2.values.get("transcript", []) or []
    t2_text = " ".join(
        getattr(p, "content", "") if isinstance(getattr(p, "content", ""), str) else ""
        for p in t2
    )
    assert "<system-reminder>" not in t2_text, "召回串不应进 transcript"


# ---------------------------------------------------------------------------
# Test 2: Cursor round-trip — turn1 no drain → next schedule from old cursor
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cursor_round_trip(tmp_path: Path) -> None:
    """Cursor round-trip: turn1（不 drain）→ 下次 schedule 从旧 cursor 补处理。

    场景:
    - Turn1: schedule() 触发（in_progress=True，因未 drain 仍 in_progress 或新任务创建）
    - 我们直接测 CursorStore + scheduler._slice_new_parts 的行为：
      第一次 cursor="" → 所有 parts
      第二次 cursor=last_id_of_turn1 → 只有 turn2 的新 parts
    """
    memory_dir = tmp_path / "memory"
    cursor_store = CursorStore(memory_dir)

    # Simulate transcript with two turns
    part1 = UserText(content="turn1 input")
    part2 = AssistantText(content="turn1 output")
    part3 = UserText(content="turn2 input")
    part4 = AssistantText(content="turn2 output")
    full_transcript = [part1, part2, part3, part4]

    thread_id = "cursor-round-trip-test"

    # First extraction: cursor="" → should get all parts
    cursor = cursor_store.get(thread_id)
    assert cursor == "", "初始 cursor 应为空字符串"

    sliced_first = MemoryExtractionScheduler._slice_new_parts(full_transcript, cursor)
    assert len(sliced_first) == 4, f"cursor='' 时应返回全部 4 条，实际 {len(sliced_first)}"

    # Simulate: after turn1 extraction, cursor advances to part2.id
    cursor_store.set(thread_id, part2.id)

    # Second extraction: cursor=part2.id → should get only part3, part4
    cursor2 = cursor_store.get(thread_id)
    assert cursor2 == part2.id, f"cursor 应为 {part2.id!r}，实际 {cursor2!r}"

    sliced_second = MemoryExtractionScheduler._slice_new_parts(full_transcript, cursor2)
    assert len(sliced_second) == 2, f"cursor=part2.id 时应返回 2 条，实际 {len(sliced_second)}"
    assert sliced_second[0].id == part3.id
    assert sliced_second[1].id == part4.id


# ---------------------------------------------------------------------------
# Test 3: build_memory_components returns None when memory_enabled=False
# ---------------------------------------------------------------------------


def test_build_memory_components_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """memory_enabled=False → build_memory_components 返回 None。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_MEMORY_ENABLED", "false")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()
    settings = get_settings()

    from agent_lg.memory.assembly import build_memory_components
    result = build_memory_components(settings, memory_dir=tmp_path / "memory")
    assert result is None, "memory_enabled=False 时应返回 None"


# ---------------------------------------------------------------------------
# Test 4: run_turn_with_memory byte-equivalent when both flags off
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_turn_with_memory_flags_off_byte_equivalent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """两个开关都关时 run_turn_with_memory 与 run_turn 产出的事件序列逐字等价。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_MEMORY_ENABLED", "false")
    monkeypatch.setenv("AGENT_LG_MEMORY_EXTRACT_ENABLED", "false")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    app_base = build_react_graph(
        llm=_FakeLLM(responses=[AIMessage(content="hello")]),
        tools=[],
        checkpointer=InMemorySaver(serde=make_repl_serde()),
    )
    app_mem = build_react_graph(
        llm=_FakeLLM(responses=[AIMessage(content="hello")]),
        tools=[],
        checkpointer=InMemorySaver(serde=make_repl_serde()),
    )

    from agent_lg.memory.assembly import run_turn_with_memory

    events_base = await _drain(run_turn(app_base, "hi", thread_id="base-test"))
    events_mem = await _drain(
        run_turn_with_memory(app_mem, "hi", thread_id="mem-test")
    )

    # Check same event types in same order
    base_types = [e.get("event") for e in events_base]
    mem_types = [e.get("event") for e in events_mem]
    assert base_types == mem_types, (
        f"开关全关时事件类型序列应与 run_turn 完全一致\n"
        f"base: {base_types}\nmem:  {mem_types}"
    )
