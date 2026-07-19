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


# --- memories JSON-string coercion（bedrock 兼容：LLM 把嵌套 list 序列化成 str）---

def test_extract_result_coerces_json_string_memories():
    # bedrock claude 会把 memories 数组序列化成 JSON 字符串传进 tool_use。
    # field_validator(mode="before") 应先 json.loads 救回，而非 parse failure 作废。
    raw = (
        '[{"name": "feedback-x", "type": "feedback", '
        '"description": "d", "body": "b"}]'
    )
    er = ExtractResult(memories=raw)
    assert len(er.memories) == 1
    assert er.memories[0].name == "feedback-x"
    assert er.memories[0].type == "feedback"


def test_extract_result_garbage_string_degrades_to_empty():
    # 无法 json.loads 的字符串 → 降级空列表，不抛（后台提炼不崩）
    er = ExtractResult(memories="this is not json")
    assert er.memories == []


def test_extract_result_normal_list_unaffected():
    # 正常 list 输入行为不变（回归保护）
    er = ExtractResult(memories=[{"name": "n", "type": "user", "description": "d", "body": "b"}])
    assert len(er.memories) == 1
    assert er.memories[0].name == "n"


def test_extract_result_json_string_of_non_list_degrades():
    # json.loads 出来不是 list（如标量 123、单 dict）→ 降级空列表，不抛。
    # 与 garbage-string 策略一致：救不回就宁可空,不让后台提炼崩。
    assert ExtractResult(memories="123").memories == []
    assert ExtractResult(memories='{"name": "x"}').memories == []


# ---------------------------------------------------------------------------
# RecallSelection
# ---------------------------------------------------------------------------

def test_recall_selection_empty_default():
    rs = RecallSelection()
    assert rs.selected_files == []


def test_recall_selection_constructs():
    rs = RecallSelection(selected_files=["alice-prefs.md", "feedback-x.md"])
    assert len(rs.selected_files) == 2


def test_recall_selection_coerces_json_string():
    # 同 memories：bedrock 可能把 selected_files 数组序列化成 JSON 字符串。
    rs = RecallSelection(selected_files='["a.md", "b.md"]')
    assert rs.selected_files == ["a.md", "b.md"]


def test_recall_selection_garbage_string_degrades_to_empty():
    assert RecallSelection(selected_files="not json").selected_files == []
    assert RecallSelection(selected_files="123").selected_files == []
