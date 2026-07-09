"""resume 加载编排层。

数据流:
  archive_dir + thread_id
    → 查 index (list_sessions) 确认存在
    → acquire_thread_lock (持锁进 with-scope)
    → load_session (读 JSONL,返 Transcript)
    → sanitize_transcript (纯函数,返 full + appended)
    → 若 appended 非空: ArchiveWriter.ensure_session + append_new 落盘
    → 返回 LoadedSession(thread_id, parts, entry, lock_stack)

调用方 (cli/resume.py) 拿到 LoadedSession 后:
- 灌回 checkpointer (apply_to_checkpointer 走 aupdate_state)
- 打 banner
- **持锁跑 REPL 全程**,退出 finally 里 lock_stack.close()

锁生命周期契约:成功返回 → 锁由 caller 通过 lock_stack.close() 释放;
失败(load/sanitize/落盘任何环节炸)→ 本函数在 raise 前保证锁已释放。
"""
from __future__ import annotations

import logging
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from agent_lg.archive.index import SessionIndexEntry
from agent_lg.archive.lock import acquire_thread_lock
from agent_lg.archive.reader import list_sessions, load_session
from agent_lg.archive.sanitize import sanitize_transcript
from agent_lg.archive.writer import ArchiveWriter
from agent_lg.transcript import Part

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedSession:
    """resume 加载结果。

    Attributes:
        thread_id: 完整 thread_id (32 hex)。
        parts: sanitize 后的完整 transcript,可直接灌回 checkpointer。
        index_entry: 该 session 的索引条目 (title / part_count / times)。
        lock_stack: ExitStack 持有 acquire_thread_lock context;调用方生命周期
            结束时 lock_stack.close() 释锁。
    """

    thread_id: str
    parts: list[Part]
    index_entry: SessionIndexEntry
    lock_stack: ExitStack


def load_for_resume(archive_dir: Path, thread_id: str) -> LoadedSession:
    """加载 + sanitize + 补落盘。

    Raises:
        FileNotFoundError: thread_id 不在 index 里(archive 找不到这条 session)。
        SessionLockError: 另一个进程已持锁。
    """
    entries = {e.thread_id: e for e in list_sessions(archive_dir)}
    if thread_id not in entries:
        raise FileNotFoundError(
            f"unknown session thread_id={thread_id[:8]} in {archive_dir}"
        )
    entry = entries[thread_id]

    lock_stack = ExitStack()
    lock_stack.enter_context(acquire_thread_lock(archive_dir, thread_id))
    try:
        transcript = load_session(archive_dir, thread_id)
        full, appended = sanitize_transcript(list(transcript.parts))

        if appended:
            logger.info(
                "resume 补 synthetic ToolResult %d 条 (thread_id=%s)",
                len(appended),
                thread_id[:8],
            )
            writer = ArchiveWriter(thread_id=thread_id, archive_dir=archive_dir)
            # ensure_session 幂等:检测到 thread_id 已存在会从 index 恢复水位
            writer.ensure_session(initial_user_input="")
            writer.append_new(appended)

        return LoadedSession(
            thread_id=thread_id,
            parts=full,
            index_entry=entry,
            lock_stack=lock_stack,
        )
    except Exception:
        # 加载/sanitize/落盘任何一环炸 → 释锁再抛
        lock_stack.close()
        raise
