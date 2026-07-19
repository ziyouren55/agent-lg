"""Unit tests for recall_memories (Task A4)."""
from __future__ import annotations

import datetime

import pytest

from agent_lg.llm.client import StructuredResult
from agent_lg.memory.models import Memory, RecallSelection
from agent_lg.memory.recall import _freshness_note, recall_memories
from agent_lg.memory.store import MemoryStore


# ---------------------------------------------------------------------------
# Helpers / Fakes
# ---------------------------------------------------------------------------

class FakeClient:
    """Returns a fixed RecallSelection; used to isolate the LLM boundary."""

    def __init__(self, selected_files: list[str]) -> None:
        self._selected = selected_files

    async def call_structured(self, *, schema: type, system: str, messages: list) -> StructuredResult:
        return StructuredResult(
            parsed=RecallSelection(selected_files=self._selected),
            raw=None,
        )


class RaisingClient:
    """Simulates an LLM network/parse error."""

    async def call_structured(self, *, schema: type, system: str, messages: list) -> StructuredResult:
        raise RuntimeError("LLM failure")


class NoneClient:
    """Simulates parse failure (parsed is None)."""

    async def call_structured(self, *, schema: type, system: str, messages: list) -> StructuredResult:
        return StructuredResult(parsed=None, raw=None)


# ---------------------------------------------------------------------------
# _freshness_note (pure function — no async)
# ---------------------------------------------------------------------------

def test_freshness_note_old_memory():
    note = _freshness_note(created_at="2026-07-01", today="2026-07-19", warn_days=7)
    assert note != ""
    assert "18" in note  # 18 days ago


def test_freshness_note_fresh_memory():
    note = _freshness_note(created_at="2026-07-18", today="2026-07-19", warn_days=7)
    assert note == ""


def test_freshness_note_exactly_at_boundary():
    # exactly warn_days — NOT older-than, so no note
    note = _freshness_note(created_at="2026-07-12", today="2026-07-19", warn_days=7)
    assert note == ""


def test_freshness_note_empty_created_at():
    assert _freshness_note(created_at="", today="2026-07-19", warn_days=7) == ""


def test_freshness_note_unparseable_created_at():
    assert _freshness_note(created_at="not-a-date", today="2026-07-19", warn_days=7) == ""


# ---------------------------------------------------------------------------
# recall_memories
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_recall_injects_selected(tmp_path):
    """Selected memory's body appears in the output."""
    store = MemoryStore(tmp_path)
    store.write(Memory(
        name="feedback-vitest",
        description="用 vitest",
        type="feedback",
        created_at="2026-07-19",
        body="用 vitest 不用 jest",
    ))
    client = FakeClient(["feedback-vitest.md"])
    out = await recall_memories(
        store=store,
        client=client,
        query="帮我加测试",
        top_k=5,
        freshness_warn_days=7,
    )
    assert "vitest" in out


@pytest.mark.asyncio
async def test_recall_returns_system_reminder_wrapper(tmp_path):
    """Output is wrapped in <system-reminder> tags."""
    store = MemoryStore(tmp_path)
    store.write(Memory(
        name="feedback-vitest",
        description="用 vitest",
        type="feedback",
        created_at="2026-07-19",
        body="use vitest",
    ))
    client = FakeClient(["feedback-vitest.md"])
    out = await recall_memories(
        store=store, client=client, query="test", top_k=5, freshness_warn_days=7
    )
    assert out.startswith("<system-reminder>")
    assert out.endswith("</system-reminder>")


@pytest.mark.asyncio
async def test_recall_nothing_selected_returns_empty(tmp_path):
    """If the LLM selects nothing, return empty string."""
    store = MemoryStore(tmp_path)
    store.write(Memory(
        name="some-memory",
        description="something",
        type="user",
        created_at="2026-07-19",
        body="some body",
    ))
    client = FakeClient([])
    out = await recall_memories(
        store=store, client=client, query="irrelevant", top_k=5, freshness_warn_days=7
    )
    assert out == ""


@pytest.mark.asyncio
async def test_recall_empty_store_returns_empty(tmp_path):
    """If there are no memories at all, return empty string without calling LLM."""
    store = MemoryStore(tmp_path)
    client = RaisingClient()  # would raise if called — proves LLM not reached
    out = await recall_memories(
        store=store, client=client, query="anything", top_k=5, freshness_warn_days=7
    )
    assert out == ""


@pytest.mark.asyncio
async def test_recall_top_k_caps_selection(tmp_path):
    """selected_files[:top_k] caps results even if LLM returns more."""
    store = MemoryStore(tmp_path)
    for i in range(4):
        store.write(Memory(
            name=f"mem-{i}",
            description=f"desc {i}",
            type="project",
            created_at="2026-07-19",
            body=f"body-{i}",
        ))
    # LLM returns 4 files, top_k=2 → only first 2 selected
    all_files = [f"mem-{i}.md" for i in range(4)]
    client = FakeClient(all_files)
    out = await recall_memories(
        store=store, client=client, query="all", top_k=2, freshness_warn_days=7
    )
    # body-0 and body-1 in, body-2 and body-3 out
    assert "body-0" in out
    assert "body-1" in out
    assert "body-2" not in out
    assert "body-3" not in out


@pytest.mark.asyncio
async def test_recall_stale_index_skips_missing_file(tmp_path):
    """If selected file doesn't exist on disk, skip it gracefully."""
    store = MemoryStore(tmp_path)
    store.write(Memory(
        name="real-mem",
        description="real",
        type="user",
        created_at="2026-07-19",
        body="real body",
    ))
    # LLM returns a file that doesn't exist
    client = FakeClient(["ghost.md"])
    out = await recall_memories(
        store=store, client=client, query="anything", top_k=5, freshness_warn_days=7
    )
    assert out == ""


@pytest.mark.asyncio
async def test_recall_llm_raises_returns_empty_no_crash(tmp_path):
    """LLM exception → warn + return "" (degrade gracefully)."""
    store = MemoryStore(tmp_path)
    store.write(Memory(
        name="some-mem",
        description="some",
        type="user",
        created_at="2026-07-19",
        body="body text",
    ))
    out = await recall_memories(
        store=store, client=RaisingClient(), query="q", top_k=5, freshness_warn_days=7
    )
    assert out == ""


@pytest.mark.asyncio
async def test_recall_parse_failure_returns_empty_no_crash(tmp_path):
    """parsed=None (LLM parse failure) → warn + return ""."""
    store = MemoryStore(tmp_path)
    store.write(Memory(
        name="some-mem",
        description="some",
        type="user",
        created_at="2026-07-19",
        body="body text",
    ))
    out = await recall_memories(
        store=store, client=NoneClient(), query="q", top_k=5, freshness_warn_days=7
    )
    assert out == ""


@pytest.mark.asyncio
async def test_recall_freshness_note_injected_for_old_memory(tmp_path):
    """Memories older than warn_days get a freshness warning in the output."""
    store = MemoryStore(tmp_path)
    store.write(Memory(
        name="old-mem",
        description="old thing",
        type="reference",
        created_at="2026-06-01",  # very old
        body="old content",
    ))
    client = FakeClient(["old-mem.md"])
    out = await recall_memories(
        store=store, client=client, query="q", top_k=5, freshness_warn_days=7
    )
    # The warning should mention BOTH days count and "核实"
    assert "核实" in out and "天前" in out


@pytest.mark.asyncio
async def test_recall_no_freshness_note_for_recent_memory(tmp_path):
    """Recent memories (within warn_days) get no freshness warning."""
    store = MemoryStore(tmp_path)
    today = datetime.date.today().isoformat()
    store.write(Memory(
        name="fresh-mem",
        description="fresh thing",
        type="user",
        created_at=today,
        body="fresh content",
    ))
    client = FakeClient(["fresh-mem.md"])
    out = await recall_memories(
        store=store, client=client, query="q", top_k=5, freshness_warn_days=7
    )
    assert "核实" not in out
    assert "天前" not in out


# ---------------------------------------------------------------------------
# recall_memories — deterministic today injection
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_recall_freshness_note_deterministic_today_present(tmp_path):
    """today= injection: created_at 2026-01-01, today 2026-01-10, warn_days 7 → note present."""
    store = MemoryStore(tmp_path)
    store.write(Memory(
        name="old-inject",
        description="injectable today test",
        type="reference",
        created_at="2026-01-01",
        body="some old content",
    ))
    client = FakeClient(["old-inject.md"])
    out = await recall_memories(
        store=store,
        client=client,
        query="q",
        top_k=5,
        freshness_warn_days=7,
        today="2026-01-10",  # 9 days after created_at — exceeds warn_days=7
    )
    assert "核实" in out and "天前" in out


@pytest.mark.asyncio
async def test_recall_freshness_note_deterministic_today_absent(tmp_path):
    """today= injection: created_at 2026-01-01, today 2026-01-05, warn_days 7 → note absent."""
    store = MemoryStore(tmp_path)
    store.write(Memory(
        name="recent-inject",
        description="injectable today test",
        type="reference",
        created_at="2026-01-01",
        body="some recent content",
    ))
    client = FakeClient(["recent-inject.md"])
    out = await recall_memories(
        store=store,
        client=client,
        query="q",
        top_k=5,
        freshness_warn_days=7,
        today="2026-01-05",  # 4 days after created_at — within warn_days=7
    )
    assert "核实" not in out
    assert "天前" not in out
