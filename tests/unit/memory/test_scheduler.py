"""Unit tests for MemoryExtractionScheduler (B4).

Three test groups:
1. test_stash_latest_coalesces  — single-flight coalescing semantics (RED LINE 1: real scheduler, not mocked)
2. test_cursor_advance          — cursor advances on success; stays put on failure
3. test_new_parts_slicing       — only parts AFTER cursor watermark are fed to graph

asyncio correctness:
- FakeGraph.ainvoke records calls + sleeps briefly to simulate in-flight work
- No threading locks — all in single event loop
- Tests are async def, so asyncio loop exists for create_task
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent_lg.memory.cursor import CursorStore
from agent_lg.memory.scheduler import MemoryExtractionScheduler
from agent_lg.transcript.parts import AssistantText, UserText


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_parts(n: int) -> list:
    """Return n distinct UserText Parts with unique .id values."""
    return [UserText(content=f"msg {i}") for i in range(n)]


def _make_token():
    """Stub make_token — returns a simple dict acting as a config/token."""
    return {}


# ---------------------------------------------------------------------------
# FakeGraph
# ---------------------------------------------------------------------------

class FakeGraph:
    """Records (thread_id, new_messages) from each ainvoke call."""

    def __init__(self, *, sleep: float = 0.01, raise_on_nth: int | None = None) -> None:
        self.calls: list[dict] = []
        self._sleep = sleep
        self._raise_on_nth = raise_on_nth

    async def ainvoke(self, state: dict, config: dict | None = None) -> dict:
        self.calls.append(dict(state))
        if self._raise_on_nth is not None and len(self.calls) == self._raise_on_nth:
            raise RuntimeError("FakeGraph deliberate error")
        await asyncio.sleep(self._sleep)
        return {}


# ---------------------------------------------------------------------------
# Step 1 — Single-flight + stash-latest coalescing
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_stash_latest_coalesces(tmp_path: Path) -> None:
    """3 rapid schedule() calls → 2 graph invocations; middle transcript discarded.

    Timeline:
      schedule("t", parts1) → _in_progress=False → starts run #1 (sleep 0.01 s)
      schedule("t", parts2) → _in_progress=True  → stash parts2
      schedule("t", parts3) → _in_progress=True  → overwrite stash with parts3
      run #1 finishes → sees pending=parts3 → starts trailing run (run #2)
      run #2 finishes → pending=None → idle

    Expected: 2 total ainvoke calls; parts2 transcript silently discarded.
    """
    graph = FakeGraph(sleep=0.01)
    cursor = CursorStore(tmp_path)
    sched = MemoryExtractionScheduler(
        graph=graph,
        cursor_store=cursor,
        make_token=_make_token,
    )

    parts1 = _make_parts(1)
    parts2 = _make_parts(2)
    parts3 = _make_parts(3)

    sched.schedule("t", parts1)  # run #1 starts
    sched.schedule("t", parts2)  # in-flight → stash parts2
    sched.schedule("t", parts3)  # in-flight → overwrite stash with parts3

    # Wait long enough for both runs (each ~0.01 s, plus trailing-run dispatch overhead)
    await asyncio.sleep(0.15)

    assert len(graph.calls) == 2, (
        f"Expected 2 graph invocations (run#1 + trailing run#3), got {len(graph.calls)}"
    )
    # The second call must correspond to parts3 (3 messages), not parts2 (2 messages)
    # new_messages for parts3 = Transcript.from_parts(parts3).to_messages()
    assert len(graph.calls[1]["new_messages"]) == len(parts3)


@pytest.mark.asyncio
async def test_no_new_schedule_while_idle_runs_immediately(tmp_path: Path) -> None:
    """When scheduler is idle, schedule() fires immediately (no stash)."""
    graph = FakeGraph(sleep=0.005)
    cursor = CursorStore(tmp_path)
    sched = MemoryExtractionScheduler(
        graph=graph,
        cursor_store=cursor,
        make_token=_make_token,
    )

    parts = _make_parts(2)
    sched.schedule("t", parts)
    await asyncio.sleep(0.10)

    assert len(graph.calls) == 1


# ---------------------------------------------------------------------------
# Step 2 — Cursor advance
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cursor_advances_on_success(tmp_path: Path) -> None:
    """After a successful run, cursor must be set to transcript[-1].id."""
    graph = FakeGraph(sleep=0.001)
    cursor = CursorStore(tmp_path)
    sched = MemoryExtractionScheduler(
        graph=graph,
        cursor_store=cursor,
        make_token=_make_token,
    )

    parts = _make_parts(3)
    sched.schedule("t1", parts)
    await asyncio.sleep(0.10)

    watermark = cursor.get("t1")
    assert watermark == parts[-1].id, (
        f"Cursor should advance to last part id {parts[-1].id!r}, got {watermark!r}"
    )


@pytest.mark.asyncio
async def test_cursor_does_not_advance_on_graph_failure(tmp_path: Path) -> None:
    """When graph.ainvoke raises, cursor must NOT be advanced."""
    graph = FakeGraph(sleep=0.001, raise_on_nth=1)
    cursor = CursorStore(tmp_path)
    sched = MemoryExtractionScheduler(
        graph=graph,
        cursor_store=cursor,
        make_token=_make_token,
    )

    parts = _make_parts(2)
    sched.schedule("t1", parts)
    await asyncio.sleep(0.10)

    watermark = cursor.get("t1")
    assert watermark == "", (
        f"Cursor must stay empty after graph failure, got {watermark!r}"
    )


@pytest.mark.asyncio
async def test_scheduler_does_not_crash_on_graph_failure(tmp_path: Path) -> None:
    """Graph failure must be swallowed (warn only); scheduler remains usable."""
    graph = FakeGraph(sleep=0.001, raise_on_nth=1)
    cursor = CursorStore(tmp_path)
    sched = MemoryExtractionScheduler(
        graph=graph,
        cursor_store=cursor,
        make_token=_make_token,
    )

    parts = _make_parts(2)
    sched.schedule("t1", parts)
    await asyncio.sleep(0.10)

    # After failure, scheduler should be idle and accept new schedule
    assert not sched._in_progress
    # Second call should succeed
    parts2 = _make_parts(3)
    sched.schedule("t1", parts2)
    await asyncio.sleep(0.10)
    # First call raised (recorded), second call succeeds
    assert len(graph.calls) == 2


# ---------------------------------------------------------------------------
# Step 3 — new_parts slicing
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_only_new_parts_fed_to_graph(tmp_path: Path) -> None:
    """Graph only receives parts AFTER the cursor watermark."""
    graph = FakeGraph(sleep=0.001)
    cursor = CursorStore(tmp_path)

    # Pre-set cursor to parts[1].id — parts[0] and parts[1] are "already extracted"
    parts = _make_parts(5)
    cursor.set("t1", parts[1].id)

    sched = MemoryExtractionScheduler(
        graph=graph,
        cursor_store=cursor,
        make_token=_make_token,
    )

    sched.schedule("t1", parts)
    await asyncio.sleep(0.10)

    assert len(graph.calls) == 1
    # new_parts should be parts[2], parts[3], parts[4] — i.e., 3 parts
    assert len(graph.calls[0]["new_messages"]) == 3


@pytest.mark.asyncio
async def test_cursor_at_last_part_skips_graph(tmp_path: Path) -> None:
    """If cursor is already at transcript[-1], new_parts is empty → no graph call."""
    graph = FakeGraph(sleep=0.001)
    cursor = CursorStore(tmp_path)

    parts = _make_parts(3)
    # Cursor already points to the last part
    cursor.set("t1", parts[-1].id)

    sched = MemoryExtractionScheduler(
        graph=graph,
        cursor_store=cursor,
        make_token=_make_token,
    )

    sched.schedule("t1", parts)
    await asyncio.sleep(0.10)

    assert len(graph.calls) == 0, "No graph call when nothing is new"


@pytest.mark.asyncio
async def test_empty_cursor_processes_all_parts(tmp_path: Path) -> None:
    """When cursor is '' (first run), all parts are treated as new."""
    graph = FakeGraph(sleep=0.001)
    cursor = CursorStore(tmp_path)  # cursor.get("t1") == ""

    parts = _make_parts(4)
    sched = MemoryExtractionScheduler(
        graph=graph,
        cursor_store=cursor,
        make_token=_make_token,
    )

    sched.schedule("t1", parts)
    await asyncio.sleep(0.10)

    assert len(graph.calls) == 1
    assert len(graph.calls[0]["new_messages"]) == 4


@pytest.mark.asyncio
async def test_stale_cursor_processes_all_parts(tmp_path: Path) -> None:
    """If cursor id is not found in transcript (stale), process all parts safely."""
    graph = FakeGraph(sleep=0.001)
    cursor = CursorStore(tmp_path)
    cursor.set("t1", "nonexistent-id-xyz")

    parts = _make_parts(3)
    sched = MemoryExtractionScheduler(
        graph=graph,
        cursor_store=cursor,
        make_token=_make_token,
    )

    sched.schedule("t1", parts)
    await asyncio.sleep(0.10)

    assert len(graph.calls) == 1
    assert len(graph.calls[0]["new_messages"]) == 3


# ---------------------------------------------------------------------------
# drain()
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_drain_awaits_in_flight(tmp_path: Path) -> None:
    """drain() should return only after the in-flight task completes."""
    graph = FakeGraph(sleep=0.05)
    cursor = CursorStore(tmp_path)
    sched = MemoryExtractionScheduler(
        graph=graph,
        cursor_store=cursor,
        make_token=_make_token,
    )

    parts = _make_parts(2)
    sched.schedule("t1", parts)

    # Immediately drain — should wait for the run to finish
    await sched.drain()

    assert len(graph.calls) == 1
    assert not sched._in_progress


@pytest.mark.asyncio
async def test_drain_when_idle_returns_immediately(tmp_path: Path) -> None:
    """drain() when nothing is in-flight should return immediately."""
    graph = FakeGraph(sleep=0.001)
    cursor = CursorStore(tmp_path)
    sched = MemoryExtractionScheduler(
        graph=graph,
        cursor_store=cursor,
        make_token=_make_token,
    )

    # No schedule() called — drain should be a no-op
    await sched.drain()  # must not hang
    assert not sched._in_progress


# ---------------------------------------------------------------------------
# Iterative trailing loop — two consecutive stashes
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_two_consecutive_trailing_runs(tmp_path: Path) -> None:
    """A stash added DURING the first trailing run triggers a second trailing run.

    This verifies the iterative while-loop handles chained stashes without
    unbounded recursion.  The stack contribution of trailing runs is O(1)
    because each iteration reuses the same while-loop frame, not a new call
    frame.

    Timeline (FakeGraph.sleep=0.01 s per call):
      schedule(parts1) → run #1 starts  (_in_progress=True)
      -- run #1 in flight --
      schedule(parts2) → stash parts2
      schedule(parts3) → overwrite stash with parts3  (parts2 discarded)
      run #1 finishes → trailing iteration picks up parts3 → run #2 starts
      -- run #2 in flight --
      schedule(parts4) → stash parts4  (during trailing run)
      run #2 finishes → trailing iteration picks up parts4 → run #3 starts
      run #3 finishes → pending=None → idle

    Expected: 3 total ainvoke calls; last call carries parts4 content.
    """
    graph = FakeGraph(sleep=0.01)
    cursor = CursorStore(tmp_path)
    sched = MemoryExtractionScheduler(
        graph=graph,
        cursor_store=cursor,
        make_token=_make_token,
    )

    parts1 = _make_parts(1)
    parts2 = _make_parts(2)
    parts3 = _make_parts(3)
    parts4 = _make_parts(4)

    sched.schedule("t", parts1)   # run #1 starts
    sched.schedule("t", parts2)   # stash
    sched.schedule("t", parts3)   # overwrite stash → parts3

    # Let run #1 finish and the first trailing run (#2, parts3) begin,
    # then stash parts4 during that trailing run.
    await asyncio.sleep(0.02)     # run#1 (~0.01s) done, run#2 in-flight
    sched.schedule("t", parts4)   # stash parts4 during run #2

    # Wait for run#2 + run#3 to finish (two more ~0.01s sleeps + overhead)
    await asyncio.sleep(0.10)

    assert len(graph.calls) == 3, (
        f"Expected 3 graph invocations (run#1 + trailing#3 + trailing#4), "
        f"got {len(graph.calls)}"
    )
    assert len(graph.calls[2]["new_messages"]) == len(parts4), (
        "Third invocation should carry parts4 content"
    )
    assert not sched._in_progress, "Scheduler should be idle after all trailing runs"
