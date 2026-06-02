"""Anthropic 后端语义契约修整。

从 transcript/derive.py 搬过来。负责把可能违反 Anthropic 契约的 messages
归一到合法形态（孤儿 tool_calls 修补 + 末尾不能是 ai/system）。

调用方：llm/compat/__init__.py 的 prepare_messages 分发到这里。业务代码
（graphs/、transcript/、compaction/）不直接 import 本文件——经
prepare_messages 统一入口。
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage


def ensure_protocol_legal(messages: list[BaseMessage]) -> list[BaseMessage]:
    """占位实现，Task 2 替换为真实逻辑。"""
    raise NotImplementedError
