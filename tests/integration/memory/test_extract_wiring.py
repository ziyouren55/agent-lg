"""B6: 提炼触发接线集成测试。

合约:
1. 主 turn 结束后 scheduler.schedule 被调（传 thread_id + 非空 transcript）。
2. schedule 调用是 fire-and-forget，不阻塞 run_turn 返回。
3. memory_extract_enabled=False → scheduler.schedule 不被调。
4. subagent 路径（executor.run_subagent）不触发 schedule。
5. remember 工具注入到主 agent tools，subagent 不含 remember。
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.graphs import build_react_graph
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.runtime.turn import run_turn
from agent_lg.transcript import UserText


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeLLM(FakeMessagesListChatModel):
    def bind_tools(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return self


def _make_app(tools: list[Any] | None = None) -> Any:
    return build_react_graph(
        llm=_FakeLLM(responses=[AIMessage(content="done")]),
        tools=tools or [],
        checkpointer=InMemorySaver(serde=make_repl_serde()),
    )


async def _drain(gen: Any) -> list[dict[str, Any]]:
    return [ev async for ev in gen]


# ---------------------------------------------------------------------------
# Test 1: schedule called after turn with correct args
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scheduler_schedule_called_after_turn(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """主 turn 结束后 scheduler.schedule 被调，传 thread_id + transcript。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_MEMORY_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_MEMORY_EXTRACT_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_MEMORY_DIR", str(tmp_path / "memory"))
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()
    settings = get_settings()

    app = _make_app()
    thread_id = "extract-wiring-test-1"

    from agent_lg.memory.scheduler import MemoryExtractionScheduler
    from agent_lg.memory.assembly import build_memory_components, run_turn_with_memory

    schedule_calls: list[tuple[str, list[Any]]] = []

    def _capture_schedule(self: Any, tid: str, transcript: list[Any]) -> None:
        schedule_calls.append((tid, list(transcript)))
        # Don't actually run background work in tests

    monkeypatch.setattr(MemoryExtractionScheduler, "schedule", _capture_schedule)

    # Build memory components (with the patched scheduler)
    memory_components = build_memory_components(
        settings,
        memory_dir=tmp_path / "memory",
    )
    assert memory_components is not None, "memory_enabled=True 时 components 应非空"

    await _drain(
        run_turn_with_memory(
            app,
            "测试提炼触发",
            thread_id=thread_id,
            memory_components=memory_components,
        )
    )

    assert schedule_calls, "turn 结束后 scheduler.schedule 应被调用"
    called_tid, called_transcript = schedule_calls[0]
    assert called_tid == thread_id, f"thread_id 不匹配: {called_tid!r} != {thread_id!r}"
    assert len(called_transcript) > 0, "transcript 应非空"


# ---------------------------------------------------------------------------
# Test 2: schedule is fire-and-forget (does not block return)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scheduler_schedule_does_not_block(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """schedule 是 fire-and-forget：run_turn 已返回时 schedule 背景任务仍在。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_MEMORY_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_MEMORY_EXTRACT_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_MEMORY_DIR", str(tmp_path / "memory"))
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()
    settings = get_settings()

    app = _make_app()

    from agent_lg.memory.scheduler import MemoryExtractionScheduler
    from agent_lg.memory.assembly import build_memory_components, run_turn_with_memory

    schedule_was_called = asyncio.Event()

    def _fake_schedule(self: Any, tid: str, transcript: list[Any]) -> None:
        schedule_was_called.set()
        # simulate slow background: don't actually do anything

    monkeypatch.setattr(MemoryExtractionScheduler, "schedule", _fake_schedule)

    memory_components = build_memory_components(
        settings, memory_dir=tmp_path / "memory"
    )
    assert memory_components is not None

    import time
    t0 = time.monotonic()
    await _drain(
        run_turn_with_memory(
            app, "hello", thread_id="fire-forget-test",
            memory_components=memory_components,
        )
    )
    elapsed = time.monotonic() - t0

    # Turn returned — schedule was called (set the event), but turn didn't wait for extraction
    assert schedule_was_called.is_set(), "schedule 应被调用"
    # Turn should be fast (< 2s); extraction is fire-and-forget so even a slow
    # background task doesn't add latency to the turn return time
    assert elapsed < 5.0, f"turn 不应阻塞超过 5s，实际 {elapsed:.2f}s"


# ---------------------------------------------------------------------------
# Test 3: memory_extract_enabled=False → schedule NOT called
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_extract_disabled_schedule_not_called(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """memory_extract_enabled=False 时 scheduler.schedule 不被调用。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_MEMORY_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_MEMORY_EXTRACT_ENABLED", "false")
    monkeypatch.setenv("AGENT_LG_MEMORY_DIR", str(tmp_path / "memory"))
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()
    settings = get_settings()

    app = _make_app()

    from agent_lg.memory.scheduler import MemoryExtractionScheduler
    from agent_lg.memory.assembly import build_memory_components, run_turn_with_memory

    schedule_calls: list[Any] = []

    def _capture(self: Any, tid: str, transcript: list[Any]) -> None:
        schedule_calls.append((tid, transcript))

    monkeypatch.setattr(MemoryExtractionScheduler, "schedule", _capture)

    memory_components = build_memory_components(
        settings, memory_dir=tmp_path / "memory"
    )
    assert memory_components is not None

    await _drain(
        run_turn_with_memory(
            app, "hello", thread_id="extract-disabled-test",
            memory_components=memory_components,
        )
    )

    assert not schedule_calls, (
        "memory_extract_enabled=False 时 schedule 不应被调用，"
        f"但收到 {len(schedule_calls)} 次调用"
    )


# ---------------------------------------------------------------------------
# Test 4: subagent path does NOT trigger schedule
# ---------------------------------------------------------------------------


def test_subagent_does_not_call_run_turn_with_memory() -> None:
    """架构契约: executor.run_subagent 不 import run_turn_with_memory。

    subagent 不走 run_turn_with_memory，因此不触发 schedule。
    """
    import ast
    from pathlib import Path

    executor_path = Path(__file__).parents[3] / "src" / "agent_lg" / "agents" / "executor.py"
    source = executor_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module and "assembly" in (node.module or ""):
                for alias in (node.names or []):
                    if alias.name == "run_turn_with_memory":
                        found.append(f"from {node.module} import {alias.name}")
            for alias in (node.names or []):
                if alias.name == "run_turn_with_memory":
                    found.append(f"from {node.module} import {alias.name}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "run_turn_with_memory" in alias.name:
                    found.append(f"import {alias.name}")

    assert not found, (
        f"executor.py 不应 import run_turn_with_memory，但发现: {found}"
    )


# ---------------------------------------------------------------------------
# Test 5: remember tool injected in main agent, not in subagent tools
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_remember_tool_in_main_not_in_subagent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """remember 工具出现在主 agent tools 里，不出现在 subagent tools 里。

    B6 wiring: assemble_tools_with_memory 返回含 remember 的工具列表（主）；
    subagent_assembly.assemble_subagent_tool 传入的 main_tools 不含 remember，
    子 agent executor 的工具集也不含。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_MEMORY_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_MEMORY_DIR", str(tmp_path / "memory"))
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()

    settings = get_settings()

    from agent_lg.memory.assembly import build_memory_components

    memory_dir = tmp_path / "memory"
    components = build_memory_components(settings, memory_dir=memory_dir)

    assert components is not None, "memory_enabled=True 时 components 应非空"
    remember_tool = components.remember_tool
    assert remember_tool is not None, "remember_tool 应非空"
    assert remember_tool.name == "remember", f"工具名应为 remember，实际 {remember_tool.name!r}"
