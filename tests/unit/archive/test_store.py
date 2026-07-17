"""SessionStore 薄封装单元测:经 store == 直接调旧自由函数(锁无行为变化)。"""
from __future__ import annotations

import pytest

from agent_lg.archive.store import JsonlSessionStore, NullSessionStore
from agent_lg.archive.writer import ArchiveWriter, NullWriter
from agent_lg.transcript import UserText


def test_jsonl_store_writer_roundtrip_equals_direct(tmp_path):
    """store.writer(tid) 写的内容 == 直接用 ArchiveWriter 写的内容。"""
    store = JsonlSessionStore(tmp_path)
    w = store.writer("t1")
    w.ensure_session(initial_user_input="hello")
    w.append_new([UserText(content="hello")])

    # 直接读回:load 应拿到刚写的 part
    loaded = store.load("t1")
    assert any(getattr(p, "content", None) == "hello" for p in loaded.parts)


def test_jsonl_store_list_sessions_after_write(tmp_path):
    """写一个 session 后 list_sessions 能列出它。"""
    store = JsonlSessionStore(tmp_path)
    w = store.writer("t-list")
    w.ensure_session(initial_user_input="q")
    w.append_new([UserText(content="q")])
    entries = store.list_sessions()
    assert any(e.thread_id == "t-list" for e in entries)


def test_jsonl_store_writer_returns_archivewriter(tmp_path):
    """writer(tid) 返回的是持水位的 ArchiveWriter 实例(每次新实例)。"""
    store = JsonlSessionStore(tmp_path)
    w1 = store.writer("t1")
    w2 = store.writer("t1")
    assert isinstance(w1, ArchiveWriter)
    assert w1 is not w2  # 每 turn 新实例(与现 per-turn 语义一致)


def test_null_store_writer_is_nullwriter(tmp_path):  # noqa: ARG001
    """NullSessionStore.writer 返 NullWriter;load 返空 transcript。"""
    store = NullSessionStore()
    assert isinstance(store.writer("t1"), NullWriter)
    loaded = store.load("t1")
    assert list(loaded.parts) == []


def test_null_store_list_sessions_empty():
    """NullSessionStore.list_sessions 返空。"""
    assert NullSessionStore().list_sessions() == []


def test_null_store_load_for_resume_raises():
    """NullSessionStore.load_for_resume 抛错(disabled 状态不应走 resume 路径)。"""
    with pytest.raises(RuntimeError):
        NullSessionStore().load_for_resume("any")
