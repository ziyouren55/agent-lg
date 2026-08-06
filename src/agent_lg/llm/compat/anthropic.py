"""Anthropic 后端语义契约修整。

四步纯步骤已抽到 compat/_shared（与 openai 共享）。本文件只保留 Anthropic
的编排顺序。将来两家契约分化时，Anthropic 独有差异加在这里。
"""
from __future__ import annotations

from langchain_core.messages import BaseMessage

from ._shared import (
    drop_orphan_tool_results,
    ensure_user_terminal,
    normalize_system_to_human,
    repair_orphan_tool_calls,
)


def ensure_protocol_legal(messages: list[BaseMessage]) -> list[BaseMessage]:
    """归一 messages 到 Anthropic 协议合法形态。返回新列表，不就地修改入参。

    步骤（顺序敏感）：normalize_system_to_human → drop_orphan_tool_results
    → repair_orphan_tool_calls → ensure_user_terminal。
    """
    if not messages:
        return messages
    normalized = normalize_system_to_human(messages)
    dropped = drop_orphan_tool_results(normalized)
    repaired = repair_orphan_tool_calls(dropped)
    return ensure_user_terminal(repaired)
