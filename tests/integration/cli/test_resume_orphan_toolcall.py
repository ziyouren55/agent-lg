"""集成测:手造 archive 尾部孤儿 ToolCall → resume → 验证 sanitize 落盘幂等。"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.archive.reader import load_session
from agent_lg.archive.store import JsonlSessionStore
from agent_lg.archive.writer import ArchiveWriter
from agent_lg.cli.resume import resolve_by_prefix
from agent_lg.transcript import AssistantText, ToolCall, ToolResult, UserText


@pytest.mark.asyncio
async def test_orphan_toolcall_gets_synthetic_and_persisted(tmp_path: Path) -> None:
    """手造孤儿 → resume 补 synthetic → JSONL 落盘 → 二次 resume 无新增。"""
    thread_id = "orphan" + "0" * 26
    archive_dir = tmp_path / "archive"
    session_store = JsonlSessionStore(archive_dir)

    # seed:末尾停在 ToolCall(模拟异常退出留下的孤儿)
    call = ToolCall(tool_call_id="c1", tool_name="read_file", args={"path": "x"})
    writer = ArchiveWriter(thread_id=thread_id, archive_dir=archive_dir)
    writer.ensure_session(initial_user_input="hi")
    writer.append_new([UserText(content="hi"), AssistantText(content="thinking"), call])

    # 第 1 次 resume:应补 synthetic 且落盘
    loaded1 = resolve_by_prefix(session_store, thread_id[:8])
    try:
        tool_results = [p for p in loaded1.parts if isinstance(p, ToolResult)]
        assert len(tool_results) == 1
        assert tool_results[0].tool_call_id == "c1"
        assert tool_results[0].status == "cancelled"
    finally:
        loaded1.lock_stack.close()

    # 验证 archive JSONL 已落盘 synthetic
    transcript_disk = load_session(archive_dir, thread_id)
    disk_results = [p for p in transcript_disk.parts if isinstance(p, ToolResult)]
    assert len(disk_results) == 1

    # 第 2 次 resume:sanitize 应 no-op,无新增
    loaded2 = resolve_by_prefix(session_store, thread_id[:8])
    try:
        results2 = [p for p in loaded2.parts if isinstance(p, ToolResult)]
        assert len(results2) == 1  # 未再新增
        assert loaded2.parts == loaded1.parts
    finally:
        loaded2.lock_stack.close()
