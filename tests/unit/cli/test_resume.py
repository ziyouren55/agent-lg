"""cli/resume.py resolver / apply / banner / list_sessions_command 单测。

apply_to_checkpointer 用 FakeApp mock aupdate_state 的调用记录。
"""
from __future__ import annotations

from pathlib import Path

import pytest
from rich.console import Console

from agent_lg.archive.store import JsonlSessionStore
from agent_lg.archive.writer import ArchiveWriter
from agent_lg.cli.resume import (
    apply_to_checkpointer,
    format_resume_banner,
    list_sessions_command,
    resolve_by_prefix,
    resolve_latest,
)
from agent_lg.errors import ResumeError
from agent_lg.transcript import AssistantText, UserText


def _seed(archive_dir: Path, tid: str, msg: str) -> None:
    writer = ArchiveWriter(thread_id=tid, archive_dir=archive_dir)
    writer.ensure_session(initial_user_input=msg)
    writer.append_new([UserText(content=msg), AssistantText(content="ok")])


def test_resolve_prefix_single_match(tmp_path: Path) -> None:
    _seed(tmp_path, "aa" + "0" * 30, "hi")
    loaded = resolve_by_prefix(JsonlSessionStore(tmp_path), "aa")
    try:
        assert loaded.thread_id.startswith("aa")
    finally:
        loaded.lock_stack.close()


def test_resolve_prefix_no_match_raises(tmp_path: Path) -> None:
    _seed(tmp_path, "aa" + "0" * 30, "hi")
    with pytest.raises(ResumeError, match="no session"):
        resolve_by_prefix(JsonlSessionStore(tmp_path), "zz")


def test_resolve_prefix_ambiguous_raises(tmp_path: Path) -> None:
    _seed(tmp_path, "abc" + "0" * 29, "one")
    _seed(tmp_path, "abd" + "0" * 29, "two")
    with pytest.raises(ResumeError, match="ambiguous"):
        resolve_by_prefix(JsonlSessionStore(tmp_path), "ab")


def test_resolve_latest_empty_returns_none(tmp_path: Path) -> None:
    assert resolve_latest(JsonlSessionStore(tmp_path)) is None


def test_resolve_latest_returns_first_entry(tmp_path: Path) -> None:
    _seed(tmp_path, "aa" + "0" * 30, "first")
    _seed(tmp_path, "bb" + "0" * 30, "second")
    # list_sessions 排序按 updated_at desc,seed 顺序即时间顺序,"bb" 应最新
    loaded = resolve_latest(JsonlSessionStore(tmp_path))
    try:
        assert loaded is not None
        assert loaded.thread_id.startswith("bb")
    finally:
        loaded.lock_stack.close()


class _FakeApp:
    """mock CompiledStateGraph,只记录 aupdate_state 调用。"""

    def __init__(self) -> None:
        self.updates: list[tuple[dict[str, object], dict[str, object]]] = []

    async def aupdate_state(
        self, config: dict[str, object], values: dict[str, object], as_node: str | None = None
    ) -> None:
        self.updates.append((config, values))
        return None


@pytest.mark.asyncio
async def test_apply_to_checkpointer_seeds_full_state(tmp_path: Path) -> None:
    """apply 应把 transcript 灌 + non-transcript 全归零(不追加 UserText)。"""
    _seed(tmp_path, "aa" + "0" * 30, "hi")
    loaded = resolve_latest(JsonlSessionStore(tmp_path))
    assert loaded is not None
    try:
        app = _FakeApp()
        config = {"configurable": {"thread_id": loaded.thread_id}}

        await apply_to_checkpointer(app, loaded, config)

        assert len(app.updates) == 1
        seen_config, seen_values = app.updates[0]
        assert seen_config == config
        # transcript 应等于 loaded.parts,不追加空 UserText
        assert seen_values["transcript"] == loaded.parts
        # non-transcript 字段全归零
        assert seen_values["reflection_count"] == 0
        assert seen_values["reflection_events"] == []
        assert seen_values["prune_events"] == []
        assert seen_values["compact_events"] == []
        assert seen_values["last_input_tokens"] == 0
        assert seen_values["compact_failure_streak"] == 0
    finally:
        loaded.lock_stack.close()


def test_format_resume_banner_contains_key_info(tmp_path: Path) -> None:
    _seed(tmp_path, "abc" + "0" * 29, "design session")
    loaded = resolve_latest(JsonlSessionStore(tmp_path))
    assert loaded is not None
    try:
        banner = format_resume_banner(loaded)
        assert "abc" in banner  # thread short id
        assert "design session" in banner or loaded.index_entry.title in banner
        assert "msgs" in banner or "part" in banner  # part_count 显示
    finally:
        loaded.lock_stack.close()


def test_list_sessions_command_empty(tmp_path: Path, capsys) -> None:
    console = Console(force_terminal=False)  # non-TTY 模式
    exit_code = list_sessions_command(JsonlSessionStore(tmp_path), console)
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "no sessions" in captured.out.lower()


def test_list_sessions_command_non_tty_tsv(tmp_path: Path, capsys) -> None:
    _seed(tmp_path, "abc" + "0" * 29, "first")
    console = Console(force_terminal=False)
    exit_code = list_sessions_command(JsonlSessionStore(tmp_path), console)
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "\t" in captured.out  # TSV 分隔
    assert "abc" in captured.out  # thread_id 前缀


def test_list_sessions_command_tty_rich_table(tmp_path: Path) -> None:
    """TTY 模式:走 rich.Table,能跑通不炸即可(内容格式化交给 rich)。"""
    _seed(tmp_path, "abc" + "0" * 29, "hi")
    console = Console(force_terminal=True, record=True)
    exit_code = list_sessions_command(JsonlSessionStore(tmp_path), console)
    assert exit_code == 0
    output = console.export_text()
    assert "abc" in output  # 表格里有 thread_id
