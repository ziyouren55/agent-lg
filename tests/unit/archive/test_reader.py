"""archive/reader.py 单测。

覆盖：
1. load_session 反序列化所有 Part 类型
2. load_session 不存在 → 抛 FileNotFoundError
3. list_sessions 按 updated_at 倒序
4. 未知 type 字段 → skip + log warning
5. 损坏行（非 JSON） → skip + log warning
"""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from agent_lg.archive.reader import list_sessions, load_session
from agent_lg.archive.writer import ArchiveWriter
from agent_lg.transcript import (
    AssistantText,
    StepFinish,
    StepStart,
    ToolCall,
    ToolResult,
    UserText,
)


def _populate(tmp_path: Path, thread_id: str, parts: list, user_input: str) -> None:
    w = ArchiveWriter(thread_id=thread_id, archive_dir=tmp_path)
    w.ensure_session(initial_user_input=user_input)
    w.append_diff(parts)


def test_load_session_round_trip_all_part_types(tmp_path: Path) -> None:
    parts = [
        UserText(content="q"),
        StepStart(),
        AssistantText(content="a", metadata={"k": "v"}),
        ToolCall(tool_call_id="c1", tool_name="grep", args={"q": "x"}),
        ToolResult(tool_call_id="c1", tool_name="grep", content="r", status="ok"),
        StepFinish(reason="normal"),
    ]
    _populate(tmp_path, "t1", parts, user_input="q")

    loaded = load_session(tmp_path, "t1")
    assert len(loaded) == 6
    assert isinstance(loaded.parts[0], UserText)
    assert isinstance(loaded.parts[2], AssistantText)
    assert loaded.parts[2].metadata == {"k": "v"}
    assert isinstance(loaded.parts[3], ToolCall)
    assert loaded.parts[3].args == {"q": "x"}


def test_load_session_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_session(tmp_path, "missing")


def test_list_sessions_returns_entries_sorted_by_updated_at_desc(
    tmp_path: Path,
) -> None:
    _populate(tmp_path, "older", [UserText(content="o")], user_input="o")
    _populate(tmp_path, "newer", [UserText(content="n")], user_input="n")

    entries = list_sessions(tmp_path)
    assert [e.thread_id for e in entries] == ["newer", "older"]


def test_list_sessions_empty_when_no_index(tmp_path: Path) -> None:
    assert list_sessions(tmp_path) == []


def test_load_session_skips_unknown_type_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _populate(tmp_path, "t1", [UserText(content="q")], user_input="q")
    jsonl = tmp_path / "threads" / "t1.jsonl"
    with jsonl.open("a", encoding="utf-8") as f:
        f.write('{"type": "future_part_type", "id": "x"}\n')

    with caplog.at_level(logging.WARNING):
        loaded = load_session(tmp_path, "t1")
    assert len(loaded) == 1
    assert any("skip" in rec.message.lower() for rec in caplog.records)


def test_load_session_skips_corrupt_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _populate(tmp_path, "t1", [UserText(content="q")], user_input="q")
    jsonl = tmp_path / "threads" / "t1.jsonl"
    with jsonl.open("a", encoding="utf-8") as f:
        f.write("not json\n")

    with caplog.at_level(logging.WARNING):
        loaded = load_session(tmp_path, "t1")
    assert len(loaded) == 1
    assert any("skip" in rec.message.lower() for rec in caplog.records)
