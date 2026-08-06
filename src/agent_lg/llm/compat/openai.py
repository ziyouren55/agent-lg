"""OpenAI 后端语义契约修整。

四步纯步骤复用 compat/_shared。当前编排顺序与 anthropic 相同——两家契约合法化
在本项目 transcript 投影产物上恰好一致（真正差异在多模态投影，见
transcript.to_messages 的 openai 媒体分支）。分文件是为将来契约分化预留位置。

system 处理：OpenAI 允许 mid-stream system，但压缩摘要语义是背景上下文，且经
litellm 转发时多 system 各家后端参差，统一转 human 最稳。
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
    """归一 messages 到 OpenAI 协议合法形态。返回新列表，不就地修改入参。

    步骤（顺序敏感）：normalize_system_to_human → drop_orphan_tool_results
    → repair_orphan_tool_calls → ensure_user_terminal。
    """
    if not messages:
        return messages
    normalized = normalize_system_to_human(messages)
    dropped = drop_orphan_tool_results(normalized)
    repaired = repair_orphan_tool_calls(dropped)
    return ensure_user_terminal(repaired)
