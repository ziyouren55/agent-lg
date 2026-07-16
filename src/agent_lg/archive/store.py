"""会话存储抽象:SessionStore + SessionWriter 协议 + 文件系统实现。

JsonlSessionStore 薄封装现有 ArchiveWriter/reader/loader —— 存储逻辑一行不改,
archive_dir 被关进实现内部。将来换 SQLite = 写新实现类,消费方不动。

设计见 mydocs/specs/2026-07-16-storage-layer-abstraction-design.md §2.1。
"""
from __future__ import annotations

from pathlib import Path
from typing import NoReturn, Protocol, Sequence, runtime_checkable

from agent_lg.archive.index import SessionIndexEntry
from agent_lg.archive.loader import LoadedSession, load_for_resume
from agent_lg.archive.reader import list_sessions, load_session
from agent_lg.archive.writer import ArchiveWriter, NullWriter
from agent_lg.transcript import Part, Transcript


@runtime_checkable
class SessionWriter(Protocol):
    """单 thread 的有状态归档器(持水位)。= 现 ArchiveWriter / NullWriter 能力面。"""

    def ensure_session(self, *, initial_user_input: str) -> None: ...
    def append_new(self, parts: Sequence[Part]) -> None: ...
    def append_diff(self, transcript: Sequence[Part]) -> None: ...


@runtime_checkable
class SessionStore(Protocol):
    """会话存储抽象。封装 threads/*.jsonl + sessions.json 的全部读写。"""

    def writer(self, thread_id: str) -> SessionWriter: ...
    def load(self, thread_id: str) -> Transcript: ...
    def list_sessions(self) -> list[SessionIndexEntry]: ...
    def load_for_resume(self, thread_id: str) -> LoadedSession: ...


class JsonlSessionStore:
    """SessionStore 的文件系统实现。持有 archive_dir,转发现有自由函数。"""

    def __init__(self, archive_dir: Path) -> None:
        self._archive_dir = archive_dir

    def writer(self, thread_id: str) -> SessionWriter:
        return ArchiveWriter(thread_id=thread_id, archive_dir=self._archive_dir)

    def load(self, thread_id: str) -> Transcript:
        return load_session(self._archive_dir, thread_id)

    def list_sessions(self) -> list[SessionIndexEntry]:
        return list_sessions(self._archive_dir)

    def load_for_resume(self, thread_id: str) -> LoadedSession:
        return load_for_resume(self._archive_dir, thread_id)


class NullSessionStore:
    """archive disabled / oneshot 无归档时的实现。writer 返 NullWriter,读返空。"""

    def writer(self, thread_id: str) -> SessionWriter:  # noqa: ARG002
        return NullWriter()

    def load(self, thread_id: str) -> Transcript:  # noqa: ARG002
        return Transcript.from_parts([])

    def list_sessions(self) -> list[SessionIndexEntry]:
        return []

    def load_for_resume(self, thread_id: str) -> NoReturn:
        raise RuntimeError(
            "NullSessionStore.load_for_resume: resume requires a real archive store"
        )
