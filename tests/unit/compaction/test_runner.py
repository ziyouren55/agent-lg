"""compact_transcript 主流程：mock LLM 测路径。"""
from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from agent_lg.compaction.runner import CompactStats, compact_transcript
from agent_lg.transcript import (
    AssistantText,
    Compaction,
    UserText,
)


def _make_transcript(n: int) -> list:
    out = []
    for i in range(n):
        out.append(UserText(content=f"q{i}-" + "x" * 50))
        out.append(AssistantText(content=f"a{i}-" + "y" * 50))
    return out


@pytest.mark.asyncio
async def test_happy_path_returns_summary_and_anchor() -> None:
    fake = FakeMessagesListChatModel(
        responses=[AIMessage(content="## 目标\n做事\n## 关键上下文\n无")]
    )
    transcript = _make_transcript(10)
    new_parts, stats = await compact_transcript(
        transcript,
        llm=fake,
        split_idx=14,
        trigger="auto",
        summary_max_chars=4000,
    )
    assert stats.success is True
    assert stats.trigger == "auto"
    assert len(new_parts) == 2
    summary, anchor = new_parts
    assert isinstance(summary, AssistantText)
    assert summary.metadata["is_summary"] is True
    assert "做事" in summary.content
    assert isinstance(anchor, Compaction)
    # tail_start_id 指向 transcript[14]
    assert anchor.tail_start_id == transcript[14].id
    assert anchor.trigger == "auto"


@pytest.mark.asyncio
async def test_chars_before_after_recorded() -> None:
    fake = FakeMessagesListChatModel(responses=[AIMessage(content="短摘要")])
    transcript = _make_transcript(10)
    _, stats = await compact_transcript(
        transcript,
        llm=fake,
        split_idx=14,
        trigger="auto",
        summary_max_chars=4000,
    )
    # before > after（压缩有效果）
    assert stats.chars_before > stats.chars_after
    assert stats.chars_after > 0


@pytest.mark.asyncio
async def test_split_zero_returns_empty_and_failure() -> None:
    """split_idx=0 → 没东西可压。"""
    fake = FakeMessagesListChatModel(responses=[AIMessage(content="never called")])
    transcript = _make_transcript(2)
    new_parts, stats = await compact_transcript(
        transcript,
        llm=fake,
        split_idx=0,
        trigger="auto",
        summary_max_chars=4000,
    )
    assert new_parts == []
    assert stats.success is False
    assert "nothing" in stats.error_message.lower() or stats.error_message


@pytest.mark.asyncio
async def test_llm_error_returns_failure_stats() -> None:
    """LLM 抛错时返回 success=False，不冒泡。"""
    class BoomLLM:
        async def ainvoke(self, *args, **kwargs):
            raise RuntimeError("LLM down")

    transcript = _make_transcript(10)
    new_parts, stats = await compact_transcript(
        transcript,
        llm=BoomLLM(),  # type: ignore[arg-type]
        split_idx=14,
        trigger="auto",
        summary_max_chars=4000,
    )
    assert new_parts == []
    assert stats.success is False
    assert "LLM down" in stats.error_message


@pytest.mark.asyncio
async def test_manual_trigger_propagated_to_anchor() -> None:
    fake = FakeMessagesListChatModel(responses=[AIMessage(content="s")])
    transcript = _make_transcript(5)
    new_parts, stats = await compact_transcript(
        transcript, llm=fake, split_idx=6, trigger="manual", summary_max_chars=4000
    )
    assert stats.trigger == "manual"
    anchor = new_parts[1]
    assert isinstance(anchor, Compaction)
    assert anchor.trigger == "manual"


def test_compact_stats_is_frozen() -> None:
    """CompactStats 必须 frozen，避免 state reducer 后被改。"""
    s = CompactStats(
        success=True, trigger="auto", chars_before=100, chars_after=20
    )
    with pytest.raises((TypeError, ValueError)):
        s.success = False  # type: ignore[misc]
