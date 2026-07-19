"""记忆库路径解析。

memory_dir 默认为 `<cwd>/.agent-lg/memory/`，与 archive 同居。
可通过 AGENT_LG_MEMORY_DIR 环境变量配置到自定义目录。
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol


class _SettingsLike(Protocol):
    memory_dir: str


def resolve_memory_dir(settings: _SettingsLike) -> Path:
    """settings.memory_dir 非空 → 用它；否则 <cwd>/.agent-lg/memory/。"""
    if settings.memory_dir:
        return Path(settings.memory_dir)
    return Path.cwd() / ".agent-lg" / "memory"


def index_file(memory_dir: Path) -> Path:
    """返回记忆库索引文件路径 (MEMORY.md)。"""
    return memory_dir / "MEMORY.md"


def topic_file(memory_dir: Path, name: str) -> Path:
    """返回指定主题的记忆文件路径。"""
    return memory_dir / f"{name}.md"


def cursor_file(memory_dir: Path) -> Path:
    """返回游标文件路径 (.cursor.json)。"""
    return memory_dir / ".cursor.json"
