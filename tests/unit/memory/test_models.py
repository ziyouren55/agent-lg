import pytest
from pydantic import ValidationError

from agent_lg.memory.models import (
    ExtractResult,
    ExtractedMemory,
    Memory,
    MemoryIndexEntry,
    MemoryType,
    RecallSelection,
)


# ---------------------------------------------------------------------------
# MemoryType alias smoke-check
# ---------------------------------------------------------------------------

def test_memory_type_values():
    # MemoryType is a Literal alias — assert its exact value set, not just existence.
    from typing import get_args

    assert get_args(MemoryType) == ("user", "feedback", "project", "reference")


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

def test_memory_constructs():
    m = Memory(
        name="alice-prefs",
        description="Alice prefers dark mode",
        type="user",
        body="User prefers dark mode UI.",
    )
    assert m.name == "alice-prefs"
    assert m.type == "user"
    assert m.origin_session_id == ""
    assert m.created_at == ""


def test_memory_defaults():
    m = Memory(name="n", description="d", type="project", body="b")
    assert m.origin_session_id == ""
    assert m.created_at == ""


def test_memory_illegal_type_rejected():
    with pytest.raises(ValidationError):
        Memory(name="n", description="d", type="bogus", body="b")


def test_memory_all_valid_types():
    for t in ("user", "feedback", "project", "reference"):
        m = Memory(name="n", description="d", type=t, body="b")
        assert m.type == t


# ---------------------------------------------------------------------------
# MemoryIndexEntry
# ---------------------------------------------------------------------------

def test_memory_index_entry_constructs():
    entry = MemoryIndexEntry(title="Alice prefs", file="alice-prefs.md", hook="dark mode")
    assert entry.title == "Alice prefs"
    assert entry.file == "alice-prefs.md"
    assert entry.hook == "dark mode"


# ---------------------------------------------------------------------------
# ExtractedMemory
# ---------------------------------------------------------------------------

def test_extracted_memory_constructs():
    em = ExtractedMemory(
        name="feedback-x",
        type="feedback",
        description="some feedback",
        body="The feedback body.",
    )
    assert em.name == "feedback-x"
    assert em.update_target == ""


def test_extracted_memory_update_target_default():
    em = ExtractedMemory(name="n", type="user", description="d", body="b")
    assert em.update_target == ""


def test_extracted_memory_illegal_type_rejected():
    with pytest.raises(ValidationError):
        ExtractedMemory(name="n", type="bad", description="d", body="b")


# ---------------------------------------------------------------------------
# ExtractResult
# ---------------------------------------------------------------------------

def test_extract_result_empty_default():
    er = ExtractResult()
    assert er.memories == []


def test_extract_result_constructs_with_memories():
    em = ExtractedMemory(name="n", type="project", description="d", body="b")
    er = ExtractResult(memories=[em])
    assert len(er.memories) == 1
    assert er.memories[0].name == "n"


# ---------------------------------------------------------------------------
# RecallSelection
# ---------------------------------------------------------------------------

def test_recall_selection_empty_default():
    rs = RecallSelection()
    assert rs.selected_files == []


def test_recall_selection_constructs():
    rs = RecallSelection(selected_files=["alice-prefs.md", "feedback-x.md"])
    assert len(rs.selected_files) == 2
