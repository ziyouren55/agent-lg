"""load_for_resume 单元测试。

对齐 spec §2.3 / §5.1。loader 编排 lock → load → sanitize → 若需要则 append_new。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.archive.loader import LoadedSession, load_for_resume
from agent_lg.archive.writer import ArchiveWriter
from agent_lg.errors import SessionLockError
from agent_lg.transcript import (
    AssistantText,
    ToolCall,
    ToolResult,
    UserText,
)


def _seed_session(archive_dir: Path, thread_id: str, parts: list) -> None:
    """写一个 session 到 archive 目录,供测试消费。"""
    writer = ArchiveWriter(thread_id=thread_id, archive_dir=archive_dir)
    writer.ensure_session(initial_user_input=parts[0].content if parts else "")
    writer.append_new(parts)


def test_load_normal_no_sanitize(tmp_path: Path) -> None:
    """正常 session(无孤儿)→ parts 完整,appended 为空,lock 持有。"""
    parts = [
        UserText(content="hi"),
        AssistantText(content="hello"),
    ]
    _seed_session(tmp_path, "abc123", parts)

    loaded = load_for_resume(tmp_path, "abc123")
    try:
        assert isinstance(loaded, LoadedSession)
        assert loaded.thread_id == "abc123"
        # parts 里除了原两条,不应有额外 synthetic
        assert len(loaded.parts) == 2
        assert loaded.parts[0].content == "hi"
        assert loaded.index_entry.thread_id == "abc123"
        assert loaded.index_entry.part_count >= 2
    finally:
        loaded.lock_stack.close()


def test_load_missing_thread_raises(tmp_path: Path) -> None:
    """不存在的 thread_id → FileNotFoundError,无锁泄漏。"""
    (tmp_path / "sessions.json").write_text("[]")
    with pytest.raises(FileNotFoundError, match="unknown"):
        load_for_resume(tmp_path, "unknown")

    # 确认没留 stale 锁文件被持有(可 re-acquire)
    # 注: FileNotFoundError 抛出前 lock 都未获取,不涉及释放


def test_load_with_orphan_writes_synthetic_and_idempotent(tmp_path: Path) -> None:
    """尾部有孤儿 ToolCall → sanitize 补 synthetic 且落盘 → 二次 resume 无孤儿。"""
    call = ToolCall(tool_call_id="c1", tool_name="read_file", args={"path": "x"})
    parts = [UserText(content="q"), call]
    _seed_session(tmp_path, "orph01", parts)

    # 第一次 load: 应补 synthetic
    loaded1 = load_for_resume(tmp_path, "orph01")
    try:
        # sanitize 后 parts 应含孤儿的 ToolResult
        tool_results = [p for p in loaded1.parts if isinstance(p, ToolResult)]
        assert len(tool_results) == 1
        assert tool_results[0].tool_call_id == "c1"
        assert tool_results[0].status == "cancelled"
    finally:
        loaded1.lock_stack.close()

    # 第二次 load: 落盘已生效,应无孤儿新增
    loaded2 = load_for_resume(tmp_path, "orph01")
    try:
        tool_results2 = [p for p in loaded2.parts if isinstance(p, ToolResult)]
        assert len(tool_results2) == 1  # 与第一次相同,未再新增
        assert loaded2.parts == loaded1.parts
    finally:
        loaded2.lock_stack.close()


def test_load_lock_conflict(tmp_path: Path) -> None:
    """同 thread_id 二次 load → 第二次抛 SessionLockError。"""
    parts = [UserText(content="q"), AssistantText(content="a")]
    _seed_session(tmp_path, "lock01", parts)

    loaded1 = load_for_resume(tmp_path, "lock01")
    try:
        with pytest.raises(SessionLockError):
            load_for_resume(tmp_path, "lock01")
    finally:
        loaded1.lock_stack.close()


def test_load_releases_lock_on_error(tmp_path: Path, monkeypatch) -> None:
    """load_session 中途炸 → 锁被释放,允许后续再 acquire。"""
    parts = [UserText(content="q"), AssistantText(content="a")]
    _seed_session(tmp_path, "err01", parts)

    # monkey-patch load_session 让它炸(模拟 JSONL 严重损坏等)
    from agent_lg.archive import loader as loader_mod

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated")

    monkeypatch.setattr(loader_mod, "load_session", _boom)

    with pytest.raises(RuntimeError, match="simulated"):
        load_for_resume(tmp_path, "err01")

    # 恢复真实 load_session,应能再次 acquire
    monkeypatch.undo()
    loaded = load_for_resume(tmp_path, "err01")
    loaded.lock_stack.close()
