"""归档路径解析。

archive_dir 默认为 `<cwd>/.agent-lg/archive/`，开发期方便观察。
实际部署需通过 AGENT_LG_ARCHIVE_DIR 环境变量配置到独立目录（如
/var/lib/agent-lg/）并保证权限 0700——可能含敏感工具输出。
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol


class _SettingsLike(Protocol):
    archive_dir: str


def resolve_archive_dir(settings: _SettingsLike) -> Path:
    """settings.archive_dir 非空 → 用它；否则 <cwd>/.agent-lg/archive/。"""
    if settings.archive_dir:
        return Path(settings.archive_dir)
    return Path.cwd() / ".agent-lg" / "archive"


def session_file(archive_dir: Path, thread_id: str) -> Path:
    return archive_dir / "threads" / f"{thread_id}.jsonl"


def index_file(archive_dir: Path) -> Path:
    return archive_dir / "sessions.json"
