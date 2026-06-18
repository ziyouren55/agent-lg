"""runner mode B 集成测试 — extract + prompt + SummaryResult 集成。

使用 SpyLLMClient 断言摘要 LLM 收到的参数,不调真实 LLM。
"""

from __future__ import annotations

import pytest
from agent_lg.compaction.runner import compact_transcript
from agent_lg.transcript.parts import (
    AssistantText,
    Compaction,
    ToolCall,
    ToolResult,
    TurnEnd,
    UserText,
)
from tests.unit._spies.llm_client import SpyLLMClient


def _make_first_time_transcript() -> list:
    """简单首次压缩场景:3 个 turn,每 turn 有 ToolResult。"""
    parts = []
    for i in range(3):
        u = UserText(content=f"question {i}")
        tc = ToolCall(tool_call_id=f"c{i}", tool_name="read", args={})
        tr = ToolResult(tool_call_id=f"c{i}", tool_name="read", content=f"result {i}")
        a = AssistantText(content=f"answer {i}")
        te = TurnEnd()
        parts.extend([u, tc, tr, a, te])
    return parts


def _make_second_time_transcript() -> list:
    """第二次压缩场景:含老 summary + 老 Compaction + 新对话。"""
    old_u = UserText(content="old question before first compaction")
    old_a = AssistantText(content="old answer")
    new_u = UserText(content="new question after first compaction")
    old_summary = AssistantText(
        content="## 目标\n老目标\n## 关键决策\n旧决策",
        metadata={"is_summary": True},
    )
    anchor = Compaction(tail_start_id=new_u.id, trigger="auto")
    new_parts = []
    for i in range(3):
        u = UserText(content=f"new q{i}")
        tc = ToolCall(tool_call_id=f"nc{i}", tool_name="read", args={})
        tr = ToolResult(tool_call_id=f"nc{i}", tool_name="read", content=f"new result {i}")
        a = AssistantText(content=f"new answer {i}")
        te = TurnEnd()
        new_parts.extend([u, tc, tr, a, te])
    return [old_u, old_a, old_summary, anchor, new_u, *new_parts]


@pytest.mark.asyncio
async def test_first_time_no_old_summary_in_system() -> None:
    """首次压缩:spy.system 不含老摘要槽段。"""
    spy = SpyLLMClient()
    transcript = _make_first_time_transcript()
    await compact_transcript(
        transcript=transcript,
        client=spy,
        tail_budget_tokens=25,
        prior_streak=0,
    )
    assert spy.call_count == 1
    assert "老摘要" not in spy.last_call.system
    assert "上次压缩" not in spy.last_call.system


@pytest.mark.asyncio
async def test_second_time_system_contains_old_summary() -> None:
    """第二次压缩:spy.system 含老摘要文本。"""
    spy = SpyLLMClient()
    transcript = _make_second_time_transcript()
    await compact_transcript(
        transcript=transcript,
        client=spy,
        tail_budget_tokens=25,
        prior_streak=0,
    )
    assert spy.call_count == 1
    assert "## 目标\n老目标" in spy.last_call.system


@pytest.mark.asyncio
async def test_second_time_messages_exclude_old_raw_convo() -> None:
    """第二次压缩:spy.messages 不含锚点之前的老对话原文。"""
    spy = SpyLLMClient()
    transcript = _make_second_time_transcript()
    await compact_transcript(
        transcript=transcript,
        client=spy,
        tail_budget_tokens=25,
        prior_streak=0,
    )
    all_content = " ".join(
        m.content if isinstance(m.content, str) else str(m.content)
        for m in spy.last_call.messages
    )
    assert "old question before first compaction" not in all_content
    assert "old answer" not in all_content


@pytest.mark.asyncio
async def test_stats_has_prior_summary_set_correctly() -> None:
    """CompactStats.has_prior_summary 首次=False,第二次=True。"""
    spy1 = SpyLLMClient()
    _, stats1 = await compact_transcript(
        transcript=_make_first_time_transcript(),
        client=spy1,
        tail_budget_tokens=25,
        prior_streak=0,
    )
    assert stats1.has_prior_summary is False

    spy2 = SpyLLMClient()
    _, stats2 = await compact_transcript(
        transcript=_make_second_time_transcript(),
        client=spy2,
        tail_budget_tokens=25,
        prior_streak=0,
    )
    assert stats2.has_prior_summary is True
    assert stats2.old_summary_chars > 0


@pytest.mark.asyncio
async def test_stats_summary_output_tokens_set() -> None:
    """CompactStats.summary_output_tokens 来自 SummaryResult.output_tokens。"""
    spy = SpyLLMClient(output_tokens=77)
    _, stats = await compact_transcript(
        transcript=_make_first_time_transcript(),
        client=spy,
        tail_budget_tokens=25,
        prior_streak=0,
    )
    assert stats.summary_output_tokens == 77


@pytest.mark.asyncio
async def test_split_zero_noop_not_calling_llm() -> None:
    """split_physical==0 path (head_empty): LLM not called, streak unchanged."""
    transcript = [UserText(content="hi")]
    spy = SpyLLMClient()
    new_parts, stats = await compact_transcript(
        transcript=transcript,
        client=spy,
        tail_budget_tokens=8000,
        prior_streak=2,
    )
    assert stats.noop is True
    assert stats.noop_reason == "head_empty"
    assert stats.streak_after == 2
    assert spy.call_count == 0
