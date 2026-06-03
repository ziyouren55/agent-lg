"""archive/writer.py 单测。

覆盖：
1. NullWriter 全 no-op
2. ensure_session 创建 jsonl 文件 + 写 index entry
3. append_diff 首次：从头写
4. append_diff 重复调用：水位幂等，不重复写
5. append_diff 多次累加 + index 字段更新
6. 写入 IO 失败时 log warning 不 raise
"""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from agent_lg.archive.index import IndexStore
from agent_lg.archive.writer import ArchiveWriter, NullWriter
from agent_lg.transcript import (
    AssistantText,
    StepFinish,
    StepStart,
    ToolCall,
    ToolResult,
    UserText,
)


def test_null_writer_is_no_op(tmp_path: Path) -> None:
    w = NullWriter()
    w.ensure_session(initial_user_input="hi")
    w.append_diff([UserText(content="hi")])
    assert list(tmp_path.iterdir()) == []


def test_ensure_session_creates_jsonl_and_index_entry(tmp_path: Path) -> None:
    w = ArchiveWriter(thread_id="t1", archive_dir=tmp_path)
    w.ensure_session(initial_user_input="hello world")

    jsonl = tmp_path / "threads" / "t1.jsonl"
    assert jsonl.exists()
    assert jsonl.read_text() == ""  # 还没 append part

    entries = IndexStore(tmp_path).load()
    assert len(entries) == 1
    assert entries[0].thread_id == "t1"
    assert entries[0].title == "hello world"
    assert entries[0].part_count == 0


def test_append_diff_writes_all_parts_first_time(tmp_path: Path) -> None:
    w = ArchiveWriter(thread_id="t1", archive_dir=tmp_path)
    w.ensure_session(initial_user_input="q")
    parts = [
        UserText(content="q"),
        AssistantText(content="a"),
        StepFinish(reason="normal"),
    ]
    w.append_diff(parts)

    jsonl = tmp_path / "threads" / "t1.jsonl"
    lines = jsonl.read_text().strip().split("\n")
    assert len(lines) == 3

    entry = IndexStore(tmp_path).load()[0]
    assert entry.part_count == 3
    assert entry.last_part_id == parts[-1].id


def test_append_diff_is_idempotent(tmp_path: Path) -> None:
    """同样的 transcript 调两次 → 文件不会重复。"""
    w = ArchiveWriter(thread_id="t1", archive_dir=tmp_path)
    w.ensure_session(initial_user_input="q")
    parts = [UserText(content="q"), AssistantText(content="a")]
    w.append_diff(parts)
    w.append_diff(parts)  # 再来一次

    jsonl = tmp_path / "threads" / "t1.jsonl"
    lines = jsonl.read_text().strip().split("\n")
    assert len(lines) == 2


def test_append_diff_only_writes_new_parts(tmp_path: Path) -> None:
    w = ArchiveWriter(thread_id="t1", archive_dir=tmp_path)
    w.ensure_session(initial_user_input="q")
    p1 = UserText(content="q")
    p2 = AssistantText(content="a1")
    p3 = ToolCall(tool_call_id="c1", tool_name="grep", args={})
    p4 = ToolResult(tool_call_id="c1", tool_name="grep", content="r")

    w.append_diff([p1, p2])
    w.append_diff([p1, p2, p3, p4])  # 增量

    jsonl = tmp_path / "threads" / "t1.jsonl"
    lines = jsonl.read_text().strip().split("\n")
    assert len(lines) == 4

    entry = IndexStore(tmp_path).load()[0]
    assert entry.part_count == 4
    assert entry.last_part_id == p4.id


def test_append_diff_handles_step_markers(tmp_path: Path) -> None:
    """StepStart / StepFinish 也算 Part，照样归档。"""
    w = ArchiveWriter(thread_id="t1", archive_dir=tmp_path)
    w.ensure_session(initial_user_input="q")
    parts = [
        UserText(content="q"),
        StepStart(),
        AssistantText(content="a"),
        StepFinish(reason="normal"),
    ]
    w.append_diff(parts)

    jsonl = tmp_path / "threads" / "t1.jsonl"
    lines = jsonl.read_text().strip().split("\n")
    assert len(lines) == 4


def test_append_diff_swallows_io_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """IO 失败时 log warning 不抛——归档是旁路，不能挡住 agent。"""
    w = ArchiveWriter(thread_id="t1", archive_dir=tmp_path)
    w.ensure_session(initial_user_input="q")

    def boom(*a: object, **k: object) -> None:  # noqa: ARG001
        raise OSError("disk full")

    monkeypatch.setattr("agent_lg.archive.writer._append_lines", boom)
    with caplog.at_level(logging.WARNING):
        w.append_diff([UserText(content="q")])  # 不应 raise
    assert any("archive" in rec.message.lower() for rec in caplog.records)
