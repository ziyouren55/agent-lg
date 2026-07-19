"""动态 system prompt 附加段组装（A5）。

将项目规则（CLAUDE.md）和长期记忆索引（MEMORY.md）拼成一段附加文本，
供 graphs/react.py 通过 Callable 注入——graphs/ 不 import memory/。

公开接口：
    build_memory_system_suffix(*, project_root, store) -> str

返回的字符串直接追加在 base system prompt 之后；都空时返回 ""。
"""
from __future__ import annotations

import logging
from pathlib import Path

from agent_lg.memory.store import MemoryStore

logger = logging.getLogger(__name__)

_CLAUDE_MD_HEADER = "# 项目规则 (CLAUDE.md)"
_MEMORY_HEADER = "# 长期记忆索引 (MEMORY.md)"


def build_memory_system_suffix(
    *, project_root: Path, store: MemoryStore
) -> str:
    """组装 CLAUDE.md 和 MEMORY.md 索引的附加段。

    Args:
        project_root: 项目根目录，用于定位 CLAUDE.md。
        store: MemoryStore 实例，read_index_text() 返回 MEMORY.md 原文。

    Returns:
        附加段字符串（含两个换行作前缀以与 base prompt 分隔），
        或 "" 当两者均为空/不存在。

    IO 错误处理：
        读取 CLAUDE.md 失败 → warn 日志，当作无 CLAUDE.md 处理，不崩。
        read_index_text 内部已处理缺失，返回 ""，本函数不额外捕获。
    """
    parts: list[str] = []

    # --- CLAUDE.md ---
    claude_md_path = project_root / "CLAUDE.md"
    if claude_md_path.exists():
        try:
            claude_text = claude_md_path.read_text(encoding="utf-8")
        except OSError:
            logger.warning(
                "build_memory_system_suffix: failed to read %s, skipping",
                claude_md_path,
                exc_info=True,
            )
            claude_text = ""
        if claude_text.strip():
            parts.append(f"{_CLAUDE_MD_HEADER}\n\n{claude_text}")

    # --- MEMORY.md index ---
    index_text = store.read_index_text()
    if index_text.strip():
        parts.append(f"{_MEMORY_HEADER}\n\n{index_text}")

    if not parts:
        return ""

    # Prepend two newlines so the suffix is clearly separated from base prompt
    return "\n\n" + "\n\n".join(parts)
