"""LLM provider 适配层。

prepare_messages(messages, *, provider) 是统一入口：按 provider 分发到对应
后端的契约修整函数。当前只支持 provider="anthropic"；新增 provider 时在此
处加分支并新建 compat/<name>.py。

设计：本层是项目里唯一知道"具体后端契约"的地方。graphs/、transcript/ 不
依赖本模块的内部分支结构，只调 prepare_messages。
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage

from .anthropic import ensure_protocol_legal as _anthropic_prepare
from .openai import ensure_protocol_legal as _openai_prepare


def prepare_messages(
    messages: list[BaseMessage], *, provider: str
) -> list[BaseMessage]:
    """按 provider 分发契约修整。返回新列表，不就地修改入参。

    Raises:
        ValueError: provider 未知。
    """
    if provider == "anthropic":
        return _anthropic_prepare(messages)
    if provider == "openai":
        return _openai_prepare(messages)
    raise ValueError(f"unsupported LLM provider: {provider!r}")
