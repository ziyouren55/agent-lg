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


def test_append_new_writes_directly_without_watermark_check(tmp_path: Path) -> None:
    """append_new 契约:调用方保证是新 part,直接落盘 + 推水位,不查水位。

    REPL 续命场景:writer 从 index 恢复了上轮 _last_id;本轮入口预写
    传的 [UserText] 不含上轮水位——append_new 应该直接写,不该跳过。
    """
    # 准备:模拟续命,先用第一轮把水位推到某个 id
    w1 = ArchiveWriter(thread_id="t1", archive_dir=tmp_path)
    w1.ensure_session(initial_user_input="q1")
    parts1 = [UserText(content="q1"), AssistantText(content="a1")]
    w1.append_new(parts1)
    last_id_after_round1 = parts1[-1].id

    # 第二轮:新 writer 实例,从 index 恢复水位
    w2 = ArchiveWriter(thread_id="t1", archive_dir=tmp_path)
    w2.ensure_session(initial_user_input="q2")
    assert w2._last_id == last_id_after_round1, "应从 index 恢复水位"

    # append_new 第二轮 UserText:不在历史水位之后但 append_new 不查水位,直接写
    new_user = UserText(content="q2")
    w2.append_new([new_user])

    # 文件应该多了一行,水位推到新 UserText
    jsonl = tmp_path / "threads" / "t1.jsonl"
    lines = [ln for ln in jsonl.read_text().splitlines() if ln.strip()]
    assert len(lines) == 3, f"期望 3 行(q1+a1+q2),实际 {len(lines)}"
    assert w2._last_id == new_user.id


def test_append_new_skips_empty(tmp_path: Path) -> None:
    """空列表不写不报错。"""
    w = ArchiveWriter(thread_id="t1", archive_dir=tmp_path)
    w.ensure_session(initial_user_input="q")
    w.append_new([])
    jsonl = tmp_path / "threads" / "t1.jsonl"
    assert jsonl.read_text() == ""


def test_append_new_swallows_io_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """IO 失败 log warning 不抛。"""
    w = ArchiveWriter(thread_id="t1", archive_dir=tmp_path)
    w.ensure_session(initial_user_input="q")

    def boom(*a: object, **k: object) -> None:  # noqa: ARG001
        raise OSError("disk full")

    monkeypatch.setattr("agent_lg.archive.writer._append_lines", boom)
    with caplog.at_level(logging.WARNING):
        w.append_new([UserText(content="q")])
    assert any("append_new" in rec.message for rec in caplog.records)


def test_append_diff_warns_when_watermark_missing_in_full_transcript(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """append_diff 契约:全量必须含历史水位。缺水位 = 真异常,warn + 不写。

    这是 append_diff 与 append_new 契约边界的核心测试。
    """
    w = ArchiveWriter(thread_id="t1", archive_dir=tmp_path)
    w.ensure_session(initial_user_input="q")
    w.append_new([UserText(content="q1")])  # 推水位

    # 喂"不含水位"的全量 → warn + 不写
    with caplog.at_level(logging.WARNING):
        w.append_diff([UserText(content="无关 part")])

    assert any("watermark" in rec.message for rec in caplog.records)
    jsonl = tmp_path / "threads" / "t1.jsonl"
    lines = [ln for ln in jsonl.read_text().splitlines() if ln.strip()]
    assert len(lines) == 1, "缺水位时不应追加"
