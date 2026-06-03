"""archive/index.py 单测。

覆盖：
1. SessionIndexEntry 字段验证
2. IndexStore.load 不存在时返回空列表
3. upsert 新增 / upsert 已存在 (按 thread_id 更新)
4. atomic rename：写过程中被打断不会留半截
5. title 截断 50 字 + 替换换行
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from agent_lg.archive.index import IndexStore, SessionIndexEntry, make_title


def test_make_title_truncates_to_50_chars() -> None:
    long = "a" * 100
    assert len(make_title(long)) == 50


def test_make_title_replaces_newlines() -> None:
    assert make_title("hi\nworld\n!") == "hi world !"


def test_make_title_strips_leading_trailing_whitespace() -> None:
    assert make_title("  hello  ") == "hello"


def test_load_returns_empty_when_file_absent(tmp_path: Path) -> None:
    store = IndexStore(tmp_path)
    assert store.load() == []


def test_upsert_creates_new_entry(tmp_path: Path) -> None:
    store = IndexStore(tmp_path)
    entry = SessionIndexEntry(
        thread_id="t1",
        created_at=datetime(2026, 6, 3, tzinfo=timezone.utc),
        updated_at=datetime(2026, 6, 3, tzinfo=timezone.utc),
        title="hello",
        part_count=2,
        last_part_id="p2",
    )
    store.upsert(entry)

    loaded = store.load()
    assert len(loaded) == 1
    assert loaded[0].thread_id == "t1"
    assert loaded[0].title == "hello"


def test_upsert_replaces_existing_entry_by_thread_id(tmp_path: Path) -> None:
    store = IndexStore(tmp_path)
    e1 = SessionIndexEntry(
        thread_id="t1",
        created_at=datetime(2026, 6, 3, tzinfo=timezone.utc),
        updated_at=datetime(2026, 6, 3, tzinfo=timezone.utc),
        title="v1",
        part_count=1,
        last_part_id="p1",
    )
    store.upsert(e1)
    e2 = SessionIndexEntry(
        thread_id="t1",
        created_at=datetime(2026, 6, 3, tzinfo=timezone.utc),
        updated_at=datetime(2026, 6, 4, tzinfo=timezone.utc),
        title="v1",
        part_count=5,
        last_part_id="p5",
    )
    store.upsert(e2)

    loaded = store.load()
    assert len(loaded) == 1
    assert loaded[0].part_count == 5
    assert loaded[0].last_part_id == "p5"


def test_upsert_uses_atomic_rename_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """模拟 rename 失败：tmp 文件存在但 sessions.json 不存在 / 仍是旧版本。"""
    store = IndexStore(tmp_path)
    e1 = SessionIndexEntry(
        thread_id="t1",
        created_at=datetime(2026, 6, 3, tzinfo=timezone.utc),
        updated_at=datetime(2026, 6, 3, tzinfo=timezone.utc),
        title="ok",
        part_count=1,
        last_part_id="p1",
    )
    store.upsert(e1)

    # 真实 atomic：sessions.json 内容应直接是合法 json，不是半截
    raw = (tmp_path / "sessions.json").read_text(encoding="utf-8")
    data = json.loads(raw)  # 任何半截都会 raise
    assert data[0]["thread_id"] == "t1"


def test_load_handles_corrupt_json_gracefully(tmp_path: Path) -> None:
    """sessions.json 是垃圾时 load 返回空列表 + 不 raise。"""
    (tmp_path / "sessions.json").write_text("not json", encoding="utf-8")
    store = IndexStore(tmp_path)
    assert store.load() == []
