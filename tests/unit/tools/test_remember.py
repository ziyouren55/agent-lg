"""Unit tests for make_remember_tool (Task B5).

Tested layer: the tool factory + tool callable.
Collaborator: real MemoryStore (tmpdir) — we do NOT mock it because
the contract under test IS the tool→store write-path.
"""
from __future__ import annotations

import pytest

from agent_lg.memory.models import Memory
from agent_lg.memory.store import MemoryStore
from agent_lg.tools.remember import make_remember_tool


@pytest.fixture()
def store(tmp_path):
    return MemoryStore(tmp_path / "memories")


@pytest.fixture()
def thread_id():
    return "session-abc-123"


@pytest.fixture()
def today():
    return "2026-07-19"


# ---------------------------------------------------------------------------
# Happy-path: write lands on disk with correct fields
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_remember_writes_to_store(store, thread_id, today):
    tool = make_remember_tool(
        store=store,
        thread_id_getter=lambda: thread_id,
        today=today,
    )
    result = await tool.ainvoke(
        {
            "name": "remember",
            "args": {"name": "user-prefers-ruff", "type": "feedback", "content": "用户要求用 ruff 而非 black"},
            "type": "tool_call",
            "id": "tc1",
        }
    )
    # Result is a ToolMessage; content is the confirmation string
    from langchain_core.messages import ToolMessage
    assert isinstance(result, ToolMessage)
    content = result.content
    assert "user-prefers-ruff" in content

    # Verify disk write
    mem = store.read_memory("user-prefers-ruff.md")
    assert mem is not None
    assert isinstance(mem, Memory)
    assert mem.body == "用户要求用 ruff 而非 black"
    assert mem.origin_session_id == thread_id
    assert mem.created_at == today
    assert mem.type == "feedback"
    assert mem.name == "user-prefers-ruff"


@pytest.mark.asyncio
async def test_remember_returns_short_confirmation_containing_name(store, thread_id, today):
    tool = make_remember_tool(
        store=store,
        thread_id_getter=lambda: thread_id,
        today=today,
    )
    result = await tool.ainvoke(
        {
            "name": "remember",
            "args": {"name": "project-deadline", "type": "project", "content": "交付期限是 2026-09-01"},
            "type": "tool_call",
            "id": "tc2",
        }
    )
    from langchain_core.messages import ToolMessage
    assert isinstance(result, ToolMessage)
    # Must be short (< 80 chars) and contain the name
    assert "project-deadline" in result.content
    assert len(result.content) < 80


@pytest.mark.asyncio
async def test_remember_description_derived_from_content(store, thread_id, today):
    """description field (index hook) should be a non-empty derivation of content."""
    tool = make_remember_tool(
        store=store,
        thread_id_getter=lambda: thread_id,
        today=today,
    )
    await tool.ainvoke(
        {
            "name": "remember",
            "args": {
                "name": "user-role",
                "type": "user",
                "content": "用户是前端工程师\n擅长 React 和 TypeScript",
            },
            "type": "tool_call",
            "id": "tc3",
        }
    )
    mem = store.read_memory("user-role.md")
    assert mem is not None
    # description must be non-empty and derived from content (first line or truncation)
    assert mem.description
    assert len(mem.description) > 0
    # It should be the first line of content
    assert mem.description == "用户是前端工程师"


# ---------------------------------------------------------------------------
# Error path: invalid type → return error string, no crash, no store write
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_remember_invalid_type_returns_error_string(store, thread_id, today):
    tool = make_remember_tool(
        store=store,
        thread_id_getter=lambda: thread_id,
        today=today,
    )
    result = await tool.ainvoke(
        {
            "name": "remember",
            "args": {"name": "something", "type": "invalid_type", "content": "content here"},
            "type": "tool_call",
            "id": "tc4",
        }
    )
    from langchain_core.messages import ToolMessage
    assert isinstance(result, ToolMessage)
    content = result.content
    # Must be an error hint, not a success confirmation
    assert "user" in content or "type" in content or "无效" in content or "invalid" in content.lower()
    # Store must NOT have been written to
    assert store.read_memory("something.md") is None


@pytest.mark.asyncio
async def test_remember_invalid_type_does_not_crash(store, thread_id, today):
    """Tool must never raise; invalid type returns a string."""
    tool = make_remember_tool(
        store=store,
        thread_id_getter=lambda: thread_id,
        today=today,
    )
    # Should not raise at all
    result = await tool.ainvoke(
        {
            "name": "remember",
            "args": {"name": "x", "type": "BOGUS", "content": "y"},
            "type": "tool_call",
            "id": "tc5",
        }
    )
    assert result is not None


# ---------------------------------------------------------------------------
# thread_id_getter called at invocation time (not factory time)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_remember_thread_id_getter_called_at_invoke_time(store, today):
    """Getter must be called when tool is invoked, not when factory is called."""
    ids = ["first-session", "second-session"]
    call_count = 0

    def dynamic_getter() -> str:
        nonlocal call_count
        tid = ids[call_count % len(ids)]
        call_count += 1
        return tid

    tool = make_remember_tool(
        store=store,
        thread_id_getter=dynamic_getter,
        today=today,
    )

    await tool.ainvoke(
        {"name": "remember", "args": {"name": "mem-a", "type": "user", "content": "a"}, "type": "tool_call", "id": "tc6"}
    )
    await tool.ainvoke(
        {"name": "remember", "args": {"name": "mem-b", "type": "user", "content": "b"}, "type": "tool_call", "id": "tc7"}
    )

    mem_a = store.read_memory("mem-a.md")
    mem_b = store.read_memory("mem-b.md")
    assert mem_a is not None and mem_a.origin_session_id == "first-session"
    assert mem_b is not None and mem_b.origin_session_id == "second-session"
