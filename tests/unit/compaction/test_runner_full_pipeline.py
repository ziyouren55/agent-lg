"""runner 全管线测试 — 方向 5+6 集成。

验证:head 含超长 ToolResult 时,喂给摘要 LLM 的 messages 全部 ≤ max_chars,
且 CompactStats 中 head_tool_results_truncated / head_chars_saved_for_summary 有真值。
"""

from __future__ import annotations

import pytest
from langchain_core.messages import ToolMessage

from agent_lg.compaction.runner import compact_transcript
from agent_lg.transcript.parts import (
    AssistantText,
    ToolCall,
    ToolResult,
    TurnEnd,
    UserText,
)
from tests.unit._spies.llm_client import SpyLLMClient

_MAX_CHARS = 2000


def _make_heavy_transcript(n_turns: int = 4, content_size: int = 10_000) -> list:
    """每 turn 含一条超大 ToolResult(content_size > _MAX_CHARS)。"""
    parts = []
    for i in range(n_turns):
        u = UserText(content=f"q{i}")
        tc = ToolCall(tool_call_id=f"c{i}", tool_name="read", args={})
        tr = ToolResult(
            tool_call_id=f"c{i}", tool_name="read",
            content="x" * content_size,
        )
        a = AssistantText(content=f"answer {i}")
        te = TurnEnd()
        parts.extend([u, tc, tr, a, te])
    return parts


@pytest.mark.asyncio
async def test_spy_messages_all_within_max_chars() -> None:
    """prune_parts_for_llm(keep_turns=0) 截短后,spy messages 中 ToolMessage 内容 ≤ max_chars + marker。"""
    spy = SpyLLMClient()
    transcript = _make_heavy_transcript(n_turns=4, content_size=10_000)
    # tail_budget_tokens=3000 ≈ 1 turn (each turn ~2500 tok); leaves 3 turns in head
    await compact_transcript(
        transcript=transcript,
        client=spy,
        tail_budget_tokens=3000,
        prior_streak=0,
        tool_output_max_chars_for_llm=_MAX_CHARS,
        protected_tools_for_llm=frozenset({"task_write"}),
    )
    assert spy.call_count == 1
    for m in spy.last_call.messages:
        if isinstance(m, ToolMessage):
            content = m.content if isinstance(m.content, str) else str(m.content)
            assert len(content) <= _MAX_CHARS + 60, (
                f"ToolMessage content too long: {len(content)}"
            )


@pytest.mark.asyncio
async def test_stats_head_tool_results_truncated_nonzero() -> None:
    """head 有超长 ToolResult 时,stats.head_tool_results_truncated > 0。"""
    spy = SpyLLMClient()
    transcript = _make_heavy_transcript(n_turns=4, content_size=10_000)
    # tail_budget_tokens=3000 ≈ 1 turn; leaves 3 turns in head
    _, stats = await compact_transcript(
        transcript=transcript,
        client=spy,
        tail_budget_tokens=3000,
        prior_streak=0,
        tool_output_max_chars_for_llm=_MAX_CHARS,
        protected_tools_for_llm=frozenset({"task_write"}),
    )
    assert stats.head_tool_results_truncated > 0


@pytest.mark.asyncio
async def test_stats_head_chars_saved_positive() -> None:
    """截断节省的字符数 > 0。"""
    spy = SpyLLMClient()
    transcript = _make_heavy_transcript(n_turns=4, content_size=10_000)
    # tail_budget_tokens=3000 ≈ 1 turn; leaves 3 turns in head
    _, stats = await compact_transcript(
        transcript=transcript,
        client=spy,
        tail_budget_tokens=3000,
        prior_streak=0,
        tool_output_max_chars_for_llm=_MAX_CHARS,
        protected_tools_for_llm=frozenset({"task_write"}),
    )
    assert stats.head_chars_saved_for_summary > 0


@pytest.mark.asyncio
async def test_short_tool_results_not_truncated() -> None:
    """ToolResult 短于 max_chars 时,truncated_count=0。"""
    spy = SpyLLMClient()
    transcript = _make_heavy_transcript(n_turns=4, content_size=100)  # 100 < 2000
    # tail_budget_tokens=50: 4 turns × ~29 tok/turn ≈ 116 total > 50 → split happens
    _, stats = await compact_transcript(
        transcript=transcript,
        client=spy,
        tail_budget_tokens=50,
        prior_streak=0,
        tool_output_max_chars_for_llm=_MAX_CHARS,
        protected_tools_for_llm=frozenset({"task_write"}),
    )
    assert stats.head_tool_results_truncated == 0
    assert stats.head_chars_saved_for_summary == 0
