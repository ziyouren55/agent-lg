"""prepare_messages 分发测试。"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent_lg.llm.compat import prepare_messages


def test_anthropic_dispatch_runs_legal_check() -> None:
    """provider=anthropic 时应当跑 ensure_protocol_legal。

    用一个末尾是 ai 的 messages 列表当探针：合法化后会追加 HumanMessage。
    """
    msgs = [HumanMessage(content="q"), AIMessage(content="a")]
    out = prepare_messages(msgs, provider="anthropic")
    assert len(out) == 3
    assert isinstance(out[-1], HumanMessage)


def test_anthropic_dispatch_clean_input_idempotent() -> None:
    """已合法的 messages 经 prepare 后内容等价。"""
    msgs = [HumanMessage(content="q")]
    out = prepare_messages(msgs, provider="anthropic")
    assert out == msgs


def test_openai_dispatch_runs_legal_check() -> None:
    """provider=openai 时走 openai.ensure_protocol_legal。

    末尾 ai 的列表当探针：合法化后追加 HumanMessage。
    """
    msgs = [HumanMessage(content="q"), AIMessage(content="a")]
    out = prepare_messages(msgs, provider="openai")
    assert len(out) == 3
    assert isinstance(out[-1], HumanMessage)


def test_unknown_provider_raises_value_error() -> None:
    with pytest.raises(ValueError, match="unsupported LLM provider"):
        prepare_messages([], provider="gemini")


def test_does_not_mutate_input() -> None:
    msgs = [HumanMessage(content="q"), AIMessage(content="a")]
    snapshot_len = len(msgs)
    prepare_messages(msgs, provider="anthropic")
    assert len(msgs) == snapshot_len
