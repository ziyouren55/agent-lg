"""archive/paths.py 单测。

覆盖三件事：
1. archive_dir 非空 → 直接用
2. archive_dir 空 → fallback 到 <cwd>/.agent-lg/archive/
3. session_file / index_file 路径拼接正确
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.archive.paths import index_file, resolve_archive_dir, session_file


class _FakeSettings:
    def __init__(self, archive_dir: str) -> None:
        self.archive_dir = archive_dir


def test_resolve_archive_dir_uses_explicit_value(tmp_path: Path) -> None:
    settings = _FakeSettings(archive_dir=str(tmp_path / "custom"))
    assert resolve_archive_dir(settings) == tmp_path / "custom"


def test_resolve_archive_dir_falls_back_to_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    settings = _FakeSettings(archive_dir="")
    assert resolve_archive_dir(settings) == tmp_path / ".agent-lg" / "archive"


def test_session_file_path(tmp_path: Path) -> None:
    assert session_file(tmp_path, "abc-123") == tmp_path / "threads" / "abc-123.jsonl"


def test_index_file_path(tmp_path: Path) -> None:
    assert index_file(tmp_path) == tmp_path / "sessions.json"
