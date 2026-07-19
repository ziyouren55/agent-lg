"""Unit tests for MemoryStore (Task A3)."""
from __future__ import annotations

import threading

from agent_lg.memory.models import Memory, MemoryIndexEntry
from agent_lg.memory.store import MemoryStore


def test_write_then_read_roundtrip(tmp_path):
    store = MemoryStore(tmp_path)
    mem = Memory(name="feedback-vitest", description="用 vitest", type="feedback",
                 origin_session_id="abc", created_at="2026-07-19", body="用户要求用 vitest")
    store.write(mem)
    got = store.read_memory("feedback-vitest.md")
    assert got == mem
    # 索引也更新了
    idx = store.read_index()
    assert any(e.file == "feedback-vitest.md" for e in idx)


def test_list_skips_index_and_cursor(tmp_path):
    (tmp_path).mkdir(exist_ok=True)
    (tmp_path / "MEMORY.md").write_text("# Memory Index\n")
    (tmp_path / ".cursor.json").write_text("{}")
    store = MemoryStore(tmp_path)
    assert store.list_memories() == []


def test_read_index_missing_returns_empty(tmp_path):
    assert MemoryStore(tmp_path).read_index() == []


def test_read_index_text_missing_returns_empty_string(tmp_path):
    assert MemoryStore(tmp_path).read_index_text() == ""


def test_read_memory_missing_returns_none(tmp_path):
    store = MemoryStore(tmp_path)
    assert store.read_memory("nonexistent.md") is None


def test_index_line_uses_em_dash(tmp_path):
    store = MemoryStore(tmp_path)
    mem = Memory(name="test-em", description="em dash test", type="user",
                 body="some body")
    store.write(mem)
    text = store.read_index_text()
    assert " — " in text  # em-dash, not hyphen


def test_write_updates_existing_index_line(tmp_path):
    """Writing the same memory twice should not duplicate the index line."""
    store = MemoryStore(tmp_path)
    mem = Memory(name="dedup-test", description="first", type="user", body="v1")
    store.write(mem)
    mem2 = Memory(name="dedup-test", description="updated", type="user", body="v2")
    store.write(mem2)

    idx = store.read_index()
    matching = [e for e in idx if e.file == "dedup-test.md"]
    assert len(matching) == 1, "index must not duplicate the same file"
    # title is the slug (name), hook is the human description
    assert matching[0].title == "dedup-test"
    assert matching[0].hook == "updated"


def test_list_memories_returns_all_topics(tmp_path):
    store = MemoryStore(tmp_path)
    for i in range(3):
        mem = Memory(name=f"topic-{i}", description=f"desc {i}", type="project", body=f"body {i}")
        store.write(mem)
    mems = store.list_memories()
    assert len(mems) == 3
    names = {m.name for m in mems}
    assert names == {"topic-0", "topic-1", "topic-2"}


def test_concurrent_writes_do_not_corrupt_index(tmp_path):
    """Two concurrent writes must both appear in the index (flock serialises them)."""
    store = MemoryStore(tmp_path)
    mem_a = Memory(name="alpha", description="first", type="user", body="alpha body")
    mem_b = Memory(name="beta", description="second", type="feedback", body="beta body")

    errors: list[Exception] = []

    def write_a():
        try:
            store.write(mem_a)
        except Exception as exc:
            errors.append(exc)

    def write_b():
        try:
            store.write(mem_b)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=write_a)
    t2 = threading.Thread(target=write_b)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert not errors, f"Write errors: {errors}"

    idx = store.read_index()
    files = {e.file for e in idx}
    assert "alpha.md" in files
    assert "beta.md" in files

    assert store.read_memory("alpha.md") == mem_a
    assert store.read_memory("beta.md") == mem_b
