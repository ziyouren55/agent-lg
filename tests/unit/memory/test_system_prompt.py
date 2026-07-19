"""Unit tests for memory/system_prompt.py — build_memory_system_suffix.

Three cases:
1. has CLAUDE.md + has index → both sections in output
2. no CLAUDE.md → only index section in output
3. both empty → returns ""
"""
from __future__ import annotations

from pathlib import Path

from agent_lg.memory.models import Memory
from agent_lg.memory.store import MemoryStore
from agent_lg.memory.system_prompt import build_memory_system_suffix


def _make_store_with_memory(memory_dir: Path) -> MemoryStore:
    """Return a MemoryStore that has one written memory (so index is non-empty)."""
    store = MemoryStore(memory_dir)
    mem = Memory(
        name="test-rule",
        description="a test rule about something",
        type="user",
        origin_session_id="s1",
        created_at="2026-07-19",
        body="Always do X.",
    )
    store.write(mem)
    return store


def test_both_claude_md_and_index_present(tmp_path: Path) -> None:
    """When CLAUDE.md exists and store has index entries, both appear in output."""
    # Write a CLAUDE.md in project_root
    claude_md_content = "# Rules\n\nDo not do Y.\n"
    (tmp_path / "CLAUDE.md").write_text(claude_md_content, encoding="utf-8")

    memory_dir = tmp_path / "memory"
    store = _make_store_with_memory(memory_dir)

    result = build_memory_system_suffix(project_root=tmp_path, store=store)

    # Both sections must be present
    assert "CLAUDE.md" in result
    assert claude_md_content in result
    assert "MEMORY.md" in result
    assert "test-rule" in result  # index entry title
    assert result != ""


def test_no_claude_md_only_index(tmp_path: Path) -> None:
    """When CLAUDE.md does not exist, only the memory index section appears."""
    memory_dir = tmp_path / "memory"
    store = _make_store_with_memory(memory_dir)

    # No CLAUDE.md written in tmp_path
    result = build_memory_system_suffix(project_root=tmp_path, store=store)

    # Index section present
    assert "MEMORY.md" in result
    assert "test-rule" in result
    # CLAUDE.md section absent
    assert "CLAUDE.md" not in result
    assert result != ""


def test_both_empty_returns_empty_string(tmp_path: Path) -> None:
    """When CLAUDE.md does not exist and store has no index, return empty string."""
    memory_dir = tmp_path / "memory"
    store = MemoryStore(memory_dir)  # empty store, no writes

    # No CLAUDE.md in tmp_path either
    result = build_memory_system_suffix(project_root=tmp_path, store=store)

    assert result == ""


def test_claude_md_io_error_treated_as_missing(tmp_path: Path) -> None:
    """If CLAUDE.md cannot be read (simulated by making it a directory), treat as missing.

    Regression: IO errors must not crash — fall back to no CLAUDE.md section.
    """
    # Create a directory named CLAUDE.md to trigger read error
    (tmp_path / "CLAUDE.md").mkdir()

    memory_dir = tmp_path / "memory"
    store = _make_store_with_memory(memory_dir)

    # Should not raise; should fall back gracefully
    result = build_memory_system_suffix(project_root=tmp_path, store=store)

    # CLAUDE.md section absent (IO error treated as missing)
    assert "CLAUDE.md" not in result
    # Index still present
    assert "MEMORY.md" in result
    assert "test-rule" in result
