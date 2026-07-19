"""Unit tests for CursorStore (B3)."""
from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path

import pytest

from agent_lg.memory.cursor import CursorStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_store(tmp_path: Path) -> CursorStore:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    return CursorStore(memory_dir)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_get_missing_file_returns_empty(tmp_path: Path) -> None:
    """get() on a store with no .cursor.json returns ''."""
    store = _make_store(tmp_path)
    assert store.get("thread-1") == ""


def test_set_then_get_roundtrip(tmp_path: Path) -> None:
    """set() then get() returns the stored part_id."""
    store = _make_store(tmp_path)
    store.set("thread-1", "part-abc")
    assert store.get("thread-1") == "part-abc"


def test_multiple_threads_are_independent(tmp_path: Path) -> None:
    """set on thread-2 does not affect thread-1's value."""
    store = _make_store(tmp_path)
    store.set("thread-1", "part-111")
    store.set("thread-2", "part-222")
    assert store.get("thread-1") == "part-111"
    assert store.get("thread-2") == "part-222"


def test_set_does_not_wipe_other_threads(tmp_path: Path) -> None:
    """set on thread-2 does not delete thread-1 (read-modify-write, not overwrite)."""
    store = _make_store(tmp_path)
    store.set("thread-1", "part-111")
    store.set("thread-2", "part-222")
    # Now update thread-2 — thread-1 must survive
    store.set("thread-2", "part-222b")
    assert store.get("thread-1") == "part-111"
    assert store.get("thread-2") == "part-222b"


def test_overwrite_returns_latest(tmp_path: Path) -> None:
    """set() twice on the same thread returns the most recent part_id."""
    store = _make_store(tmp_path)
    store.set("thread-1", "part-old")
    store.set("thread-1", "part-new")
    assert store.get("thread-1") == "part-new"


def test_corrupt_file_get_returns_empty(tmp_path: Path) -> None:
    """get() with a corrupt .cursor.json returns '' and does not raise."""
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    (memory_dir / ".cursor.json").write_text("not valid json }{", encoding="utf-8")
    store = CursorStore(memory_dir)
    assert store.get("thread-1") == ""


def test_corrupt_file_set_recovers_and_writes(tmp_path: Path) -> None:
    """set() with a corrupt .cursor.json does not raise and stores the new value."""
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    (memory_dir / ".cursor.json").write_text("{{broken", encoding="utf-8")
    store = CursorStore(memory_dir)
    store.set("thread-1", "part-recover")
    assert store.get("thread-1") == "part-recover"


def test_file_written_as_valid_json(tmp_path: Path) -> None:
    """After set(), .cursor.json is valid JSON with the expected structure."""
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    store = CursorStore(memory_dir)
    store.set("thread-x", "part-y")
    raw = json.loads((memory_dir / ".cursor.json").read_text(encoding="utf-8"))
    assert raw == {"thread-x": "part-y"}


def test_get_unknown_thread_on_populated_file(tmp_path: Path) -> None:
    """get() for an unknown thread returns '' even when other threads exist."""
    store = _make_store(tmp_path)
    store.set("thread-1", "part-111")
    assert store.get("thread-unknown") == ""


def test_set_leaves_no_tmp_files(tmp_path: Path) -> None:
    """After set() calls, no leftover .cursor.*.tmp files remain (atomic rename cleanup)."""
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    store = CursorStore(memory_dir)

    for i in range(5):
        store.set(f"thread-{i}", f"part-{i}")

    leftover = list(memory_dir.glob(".cursor.*.tmp"))
    assert leftover == [], f"Unexpected temp files after set(): {leftover}"


def test_set_concurrent_no_empty_get(tmp_path: Path) -> None:
    """Concurrent set() calls on different threads: interleaved get() never returns ''
    for a thread_id that has already been set (atomic write property)."""
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir(parents=True, exist_ok=True)
    store = CursorStore(memory_dir)

    # Pre-populate so get() has something to return.
    n = 8
    for i in range(n):
        store.set(f"thread-{i}", f"part-init-{i}")

    errors: list[str] = []

    def writer(i: int) -> None:
        for j in range(20):
            store.set(f"thread-{i}", f"part-{i}-{j}")

    def reader(i: int) -> None:
        for _ in range(30):
            val = store.get(f"thread-{i}")
            if val == "":
                errors.append(f"thread-{i} returned '' after being set")

    with concurrent.futures.ThreadPoolExecutor(max_workers=n * 2) as ex:
        futs = [ex.submit(writer, i) for i in range(n)]
        futs += [ex.submit(reader, i) for i in range(n)]
        for f in concurrent.futures.as_completed(futs):
            f.result()  # re-raise any exception from threads

    assert errors == [], f"get() returned '' after set(): {errors[:5]}"
