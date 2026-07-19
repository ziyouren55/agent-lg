"""MemoryExtractionScheduler — fire-and-forget background extraction (B4).

After each MAIN turn ends, the runtime (B6) calls ``schedule(thread_id, transcript)``
(sync, fire-and-forget).  The scheduler:

1. Runs the memory graph (B2) in the background to distill memories from NEW
   transcript parts since the cursor watermark.
2. Uses **single-flight + stash-latest**: only ONE extraction runs at a time.
   If ``schedule()`` arrives while one is in-flight, the new request is stashed
   in a single slot (overwrite — latest wins, not a queue).  When the in-flight
   run finishes, ONE trailing run executes for the stashed request.
3. Advances the cursor (B3 CursorStore) to ``transcript[-1].id`` on success, so
   the next run only processes newer parts.
4. Failure → ``logger.warning``, no cursor advance (retry next turn), no crash.

asyncio safety notes
--------------------
- ``schedule()`` is sync; it calls ``asyncio.create_task`` which requires a
  running event loop.  Callers are always inside an async context (LangGraph
  async graph node or pytest-asyncio test).
- ``_in_progress`` and ``_pending`` are plain attributes mutated only in the
  event-loop coroutine ``_run``.  No threading; no lock needed.
- ``_run`` drains pending requests in an iterative ``while`` loop (O(1) stack
  depth regardless of trailing-run count).  ``_pending`` is cleared inside the
  ``finally`` block with no ``await`` between the read and the clear, preserving
  cooperative-scheduling atomicity.
- ``make_token`` produces an independent cancellation token per run so background
  work is not cancelled by the main turn's Ctrl+C.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Callable

from agent_lg.memory.cursor import CursorStore
from agent_lg.transcript.parts import Part
from agent_lg.transcript.transcript import Transcript

logger = logging.getLogger(__name__)


class MemoryExtractionScheduler:
    """Schedules background memory extraction after each turn.

    Args:
        graph:        A compiled memory graph (or test double) with an
                      ``async def ainvoke(state, config=None)`` method.
        cursor_store: B3 CursorStore for per-thread watermarks.
        make_token:   Zero-arg callable that returns an independent
                      run config dict (e.g. ``{"configurable": {...}}``).
                      Called once per run so each background job has its own
                      cancellation scope independent of the main turn.
    """

    def __init__(
        self,
        *,
        graph: object,
        cursor_store: CursorStore,
        make_token: Callable[[], dict],
    ) -> None:
        self._graph = graph
        self._cursor_store = cursor_store
        self._make_token = make_token

        # Single-flight state — mutated only on the event loop thread.
        self._in_progress: bool = False
        self._pending: tuple[str, list[Part]] | None = None

        # Track the current in-flight asyncio.Task so drain() can await it.
        self._task: asyncio.Task | None = None  # type: ignore[type-arg]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def schedule(self, thread_id: str, transcript: list[Part]) -> None:
        """Fire-and-forget: schedule a memory extraction run for *transcript*.

        Sync entry point; internally creates an asyncio.Task (requires a
        running event loop — always true inside async LangGraph nodes or
        pytest-asyncio tests).

        Single-flight semantics:
        - If idle → start immediately.
        - If in-flight → overwrite the single stash slot (latest wins).
        """
        if self._in_progress:
            # Overwrite stash — latest transcript has the most messages.
            self._pending = (thread_id, transcript)
            return

        self._in_progress = True
        self._task = asyncio.create_task(self._run(thread_id, transcript))

    async def drain(self) -> None:
        """Await the current in-flight task (if any).

        Provided for tests and future use.  The MVP exit path does not call
        this, but it is required by the B4 interface.
        """
        if self._task is not None and not self._task.done():
            await self._task

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _run(self, thread_id: str, transcript: list[Part]) -> None:
        """Core extraction coroutine — drains pending requests iteratively.

        Runs the first item, then keeps draining the single-slot stash in a
        ``while`` loop so every trailing run reuses the same stack frame
        (O(1) stack depth regardless of how many trailing cycles occur).

        Invariants preserved:
        1. ``_in_progress`` stays True for the entire duration (initial +
           all trailing iterations); only flips to False when the stash is
           empty — so a concurrent ``schedule()`` during any iteration still
           stashes, never starts a second task.
        2. The read-clear-decide block in ``finally`` has no ``await`` between
           statements (cooperative-scheduling atomicity).
        3. ``schedule()`` and ``drain()`` are unchanged.
        """
        current: tuple[str, list[Part]] | None = (thread_id, transcript)
        while current is not None:
            try:
                await self._run_once(*current)
            finally:
                # No await between these lines — atomically decide next iteration.
                if self._pending is not None:
                    current = self._pending
                    self._pending = None
                    # _in_progress stays True: we're still the single active runner.
                else:
                    self._in_progress = False
                    current = None

    async def _run_once(self, thread_id: str, transcript: list[Part]) -> None:
        """Execute one extraction: slice new parts → ainvoke → advance cursor.

        On failure → warn, no cursor advance (scheduler stays live for next
        iteration / next turn).
        """
        try:
            cursor = self._cursor_store.get(thread_id)
            new_parts = self._slice_new_parts(transcript, cursor)

            if not new_parts:
                # Nothing new — skip graph call entirely.
                return

            new_messages = Transcript.from_parts(new_parts).to_messages()
            config = self._make_token()

            await self._graph.ainvoke(  # type: ignore[attr-defined]
                {
                    "new_messages": new_messages,
                    "manifest": "",   # B4 does not build manifest; caller/B6 can extend later
                    "thread_id": thread_id,
                },
                config,
            )

            # Advance cursor only on success.
            self._cursor_store.set(thread_id, transcript[-1].id)

        except Exception:
            logger.warning(
                "MemoryExtractionScheduler: extraction failed for thread %r — "
                "cursor not advanced, will retry next turn",
                thread_id,
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _slice_new_parts(transcript: list[Part], cursor: str) -> list[Part]:
        """Return parts that come AFTER the part whose .id == cursor.

        Edge cases:
        - cursor == "" (first run) → return ALL parts.
        - cursor not found (stale) → return ALL parts (safe; B2 write is
          idempotent, at worst re-distills the same content).
        - cursor == transcript[-1].id → return [] (nothing new).
        """
        if not cursor:
            return list(transcript)

        for idx, part in enumerate(transcript):
            if part.id == cursor:
                return list(transcript[idx + 1:])

        # Stale cursor — process everything.
        logger.debug(
            "MemoryExtractionScheduler: cursor %r not found in transcript "
            "(%d parts) — processing all parts",
            cursor,
            len(transcript),
        )
        return list(transcript)
