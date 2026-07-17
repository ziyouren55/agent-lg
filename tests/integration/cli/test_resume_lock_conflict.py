"""集成测:两个"进程"(同进程用两个 loaded 对象模拟)同时 resume 同 thread_id →
第二个抛 SessionLockError。"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.archive.store import JsonlSessionStore
from agent_lg.archive.writer import ArchiveWriter
from agent_lg.cli.resume import resolve_by_prefix
from agent_lg.errors import SessionLockError
from agent_lg.transcript import AssistantText, UserText


@pytest.mark.asyncio
async def test_double_resume_second_raises_lock_error(tmp_path: Path) -> None:
    thread_id = "lock" + "0" * 28
    archive_dir = tmp_path / "archive"
    session_store = JsonlSessionStore(archive_dir)

    # seed
    writer = ArchiveWriter(thread_id=thread_id, archive_dir=archive_dir)
    writer.ensure_session(initial_user_input="hi")
    writer.append_new([UserText(content="hi"), AssistantText(content="hello")])

    loaded1 = resolve_by_prefix(session_store, thread_id[:8])
    try:
        with pytest.raises(SessionLockError, match="lock"):
            resolve_by_prefix(session_store, thread_id[:8])
    finally:
        loaded1.lock_stack.close()

    # 释放后应可再 resume
    loaded2 = resolve_by_prefix(session_store, thread_id[:8])
    try:
        assert loaded2.thread_id == thread_id
    finally:
        loaded2.lock_stack.close()
