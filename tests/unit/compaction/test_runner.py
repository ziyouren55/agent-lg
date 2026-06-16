"""compact_transcript 主流程：mock LLMClient 测路径。"""
from __future__ import annotations

import pytest

from agent_lg.compaction.runner import CompactStats, compact_transcript
from agent_lg.transcript import (
    AssistantText,
    Compaction,
    UserText,
)


class _FakeClient:
    """实现 LLMClient.summarize 即可；call / call_structured 不会被调到。"""

    def __init__(
        self,
        *,
        summary: str = "summary",
        raise_exc: BaseException | None = None,
    ) -> None:
        self.summary = summary
        self.raise_exc = raise_exc
        self.last_call: dict | None = None

    async def summarize(
        self,
        *,
        system: str,
        messages: list,
        trailing_user_prompt: str,
    ) -> str:
        self.last_call = {
            "system": system,
            "messages": messages,
            "trailing_user_prompt": trailing_user_prompt,
        }
        if self.raise_exc is not None:
            raise self.raise_exc
        return self.summary


def _make_transcript(n: int) -> list:
    out = []
    for i in range(n):
        out.append(UserText(content=f"q{i}-" + "x" * 50))
        out.append(AssistantText(content=f"a{i}-" + "y" * 50))
    return out


@pytest.mark.asyncio
async def test_happy_path_returns_summary_and_anchor() -> None:
    client = _FakeClient(summary="## 目标\n做事\n## 关键上下文\n无")
    transcript = _make_transcript(10)
    new_parts, stats = await compact_transcript(
        transcript,
        client=client,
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
    client = _FakeClient(summary="短摘要")
    transcript = _make_transcript(10)
    _, stats = await compact_transcript(
        transcript,
        client=client,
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
    client = _FakeClient(summary="never called")
    transcript = _make_transcript(2)
    new_parts, stats = await compact_transcript(
        transcript,
        client=client,
        split_idx=0,
        trigger="auto",
        summary_max_chars=4000,
    )
    assert new_parts == []
    assert stats.success is False
    assert "nothing" in stats.error_message.lower() or stats.error_message
    # client.summarize 不应被调到
    assert client.last_call is None


@pytest.mark.asyncio
async def test_llm_error_returns_failure_stats() -> None:
    """LLM 抛错时返回 success=False，不冒泡。"""
    client = _FakeClient(raise_exc=RuntimeError("LLM down"))
    transcript = _make_transcript(10)
    new_parts, stats = await compact_transcript(
        transcript,
        client=client,
        split_idx=14,
        trigger="auto",
        summary_max_chars=4000,
    )
    assert new_parts == []
    assert stats.success is False
    assert "LLM down" in stats.error_message


@pytest.mark.asyncio
async def test_manual_trigger_propagated_to_anchor() -> None:
    client = _FakeClient(summary="s")
    transcript = _make_transcript(5)
    new_parts, stats = await compact_transcript(
        transcript,
        client=client,
        split_idx=6,
        trigger="manual",
        summary_max_chars=4000,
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


def test_compact_stats_new_fields_default():
    """新增观测字段必须有合理默认,旧调用点不传也能构造。"""
    from agent_lg.compaction.runner import CompactStats

    s = CompactStats(
        replaced_count=0,
        appended_summary_id=None,
        tokens_before=0,
        tokens_after=0,
    )
    assert s.noop is False
    assert s.noop_reason is None
    assert s.kept_turns == 0
    assert s.kept_steps == 0
    assert s.tail_tokens == 0
    assert s.tail_budget_tokens is None
    assert s.summary_output_tokens is None
    assert s.post_compact_view_tokens == 0
    assert s.still_overflow is False
    assert s.streak_after == 0
    assert s.breaker_tripped is False


def test_compact_stats_noop_reason_literal():
    """noop_reason 仅接受 head_empty / tail_too_large / None。"""
    import pytest
    from pydantic import ValidationError
    from agent_lg.compaction.runner import CompactStats

    # 合法
    CompactStats(
        replaced_count=0,
        appended_summary_id=None,
        tokens_before=0,
        tokens_after=0,
        noop=True,
        noop_reason="head_empty",
    )
    CompactStats(
        replaced_count=0,
        appended_summary_id=None,
        tokens_before=0,
        tokens_after=0,
        noop=True,
        noop_reason="tail_too_large",
    )
    # 非法
    with pytest.raises(ValidationError):
        CompactStats(
            replaced_count=0,
            appended_summary_id=None,
            tokens_before=0,
            tokens_after=0,
            noop_reason="other",  # type: ignore[arg-type]
        )


def test_compact_stats_streak_and_breaker():
    """streak_after / breaker_tripped 字段单纯接受赋值即可,不做交叉校验。"""
    from agent_lg.compaction.runner import CompactStats

    s = CompactStats(
        replaced_count=0,
        appended_summary_id=None,
        tokens_before=0,
        tokens_after=0,
        streak_after=3,
        breaker_tripped=True,
    )
    assert s.streak_after == 3
    assert s.breaker_tripped is True
