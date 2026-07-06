"""compact_transcript 主流程：mock LLMClient 测路径。

方向 4 改造后的契约 (Task 5):
- 入参用 tail_budget_tokens 取代旧 preserve_recent_chars
- 返回 (new_parts, stats)：成功路径 new_parts=[summary, anchor]; noop / LLM 失败 new_parts=[]
- noop 分支区分 head_empty (split==0) / tail_too_large (split==len(view))
- 结构性失败 (tail_too_large / still_overflow) → streak +1
- head_empty 是上游误判, 不计 streak (spec §4.4)
- 成功且非 still_overflow → streak 重置为 0
- LLM 失败 → 抛异常,不写 stats(streak 由 caller 维持)
"""
from __future__ import annotations

import pytest
from typing import Any

from agent_lg.compaction.runner import CompactStats, compact_transcript
from agent_lg.transcript import (
    AssistantText,
    Compaction,
    StepStart,
    ToolCall,
    ToolResult,
    TurnEnd,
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
        self.call_count: int = 0

    async def summarize(
        self,
        *,
        system: str,
        messages: list,
        trailing_user_prompt: str,
    ) -> "SummaryResult":
        from agent_lg.llm.client import SummaryResult
        self.call_count += 1
        self.last_call = {
            "system": system,
            "messages": messages,
            "trailing_user_prompt": trailing_user_prompt,
        }
        if self.raise_exc is not None:
            raise self.raise_exc
        return SummaryResult(text=self.summary, output_tokens=None)


def _make_transcript(n: int) -> list:
    """旧 helper:n 个简单 user/assistant 对话 (没有 turn 边界)。

    注意:这种平铺结构没有 TurnEnd,policy 算法把整个 view 当成"单个 turn"
    处理,主要给"轻量"路径测试用 (split==0 / split==len 边界)。
    """
    out = []
    for i in range(n):
        out.append(UserText(content=f"q{i}-" + "x" * 50))
        out.append(AssistantText(content=f"a{i}-" + "y" * 50))
    return out


def _make_transcript_with_n_turns(n: int) -> list:
    """造 n 个完整 turn (UserText + StepStart + AssistantText + TurnEnd)。

    每 turn ~200 chars(50 tokens)。给 happy_path / still_overflow 留足切点空间。
    """
    out = []
    for i in range(n):
        out.append(UserText(content=f"q{i}-" + "x" * 100))
        out.append(StepStart())
        out.append(AssistantText(content=f"a{i}-" + "y" * 100))
        out.append(TurnEnd(reason="normal"))
    return out


def _make_transcript_with_one_huge_tool_result() -> list:
    """造一个 view, 末 turn 第 1 个 step 单独就 > tail_budget → tail_too_large。

    末 turn = UserText + step (StepStart + ToolCall + ToolResult巨大) + TurnEnd
    巨大 ToolResult ~25K tokens, budget=50 tokens → 第 1 step 撑不下 → split==len。
    """
    head_user = UserText(content="head")
    head_step = StepStart()
    head_asst = AssistantText(content="head reply")
    head_end = TurnEnd(reason="normal")

    last_user = UserText(content="last")
    last_step = StepStart()
    last_asst = AssistantText(content="x" * 50)
    last_call = ToolCall(tool_call_id="c1", tool_name="t", args={})
    huge_result = ToolResult(
        tool_call_id="c1", tool_name="t", content="r" * 100_000
    )
    last_end = TurnEnd(reason="normal")
    return [
        head_user, head_step, head_asst, head_end,
        last_user, last_step, last_asst, last_call, huge_result, last_end,
    ]


# =========================================================================
# 方向 4 新测试 (Task 5)
# =========================================================================


@pytest.mark.asyncio
async def test_compact_transcript_head_empty_returns_noop() -> None:
    """整个 view 都装得下 tail_budget — split=0, noop, head_empty。

    构造极小 view + 极大 budget → policy 返回 0 (整张 view 都进 tail) → runner
    走 head_empty 分支,不调 LLM。
    """
    t = _make_transcript_with_n_turns(3)
    client = _FakeClient(summary="should not be called")

    new_parts, stats = await compact_transcript(
        transcript=t,
        client=client,
        tail_budget_tokens=10**9,  # 超大,view 全装得下 → split=0
        failure_streak_max=3,
        prior_streak=0,
    )

    assert new_parts == []
    assert stats.noop is True
    assert stats.noop_reason == "head_empty"
    assert stats.replaced_count == 0
    assert stats.appended_summary_id is None
    assert stats.streak_after == 0  # spec §4.4: head_empty 不计 streak (上游误判)
    assert stats.breaker_tripped is False
    assert client.call_count == 0  # 没调 LLM


@pytest.mark.asyncio
async def test_compact_transcript_head_empty_preserves_prior_streak() -> None:
    """spec §4.4: head_empty 是上游误判, 不计 streak。

    传 prior_streak=2,head_empty 路径下 streak_after 必须仍是 2,不是 3。
    """
    t = _make_transcript_with_n_turns(3)
    client = _FakeClient(summary="not called")

    new_parts, stats = await compact_transcript(
        transcript=t,
        client=client,
        tail_budget_tokens=10**9,  # 触发 head_empty
        failure_streak_max=3,
        prior_streak=2,
    )

    assert new_parts == []
    assert stats.noop is True
    assert stats.noop_reason == "head_empty"
    assert stats.streak_after == 2  # 不变
    assert stats.breaker_tripped is False
    assert client.call_count == 0


@pytest.mark.asyncio
async def test_compact_transcript_split_at_view_end_is_tail_too_large() -> None:
    """split == len(view): 单 step 比整个 budget 还大 → tail_too_large。"""
    t = _make_transcript_with_one_huge_tool_result()
    client = _FakeClient(summary="not called")

    new_parts, stats = await compact_transcript(
        transcript=t,
        client=client,
        tail_budget_tokens=50,  # 末 step ToolResult ~25K tokens 远超
        failure_streak_max=3,
        prior_streak=2,
    )

    assert new_parts == []
    assert stats.noop is True
    assert stats.noop_reason == "tail_too_large"
    assert stats.streak_after == 3
    assert stats.breaker_tripped is True  # 2+1=3, 触顶
    assert client.call_count == 0


@pytest.mark.asyncio
async def test_compact_transcript_happy_path_resets_streak() -> None:
    """正常找到切点 → 调 LLM → 写 summary → streak 重置 0。

    _FakeClient.summarize 返 SummaryResult(text=..., output_tokens=None),
    故 stats.summary_output_tokens 仍为 None。
    """
    t = _make_transcript_with_n_turns(5)  # 5 turn ~250 tokens
    client = _FakeClient(summary="历史 5 turn 摘要")

    new_parts, stats = await compact_transcript(
        transcript=t,
        client=client,
        tail_budget_tokens=80,  # 末 2 turn ~100 tokens, 撑不下 → 走细切, head 非空
        failure_streak_max=3,
        prior_streak=2,
    )

    assert stats.noop is False
    assert stats.replaced_count > 0
    assert stats.appended_summary_id is not None
    assert len(new_parts) == 2
    summary, anchor = new_parts
    assert isinstance(summary, AssistantText)
    assert summary.metadata.get("is_summary") is True
    assert isinstance(anchor, Compaction)
    assert stats.appended_summary_id == summary.id
    assert stats.kept_turns >= 1
    assert stats.kept_steps >= 1
    assert stats.tail_tokens > 0
    assert stats.tail_budget_tokens == 80
    # _FakeClient 不提供 output_tokens → SummaryResult(output_tokens=None)
    assert stats.summary_output_tokens is None
    assert stats.streak_after == 0  # 成功 → 重置
    assert stats.breaker_tripped is False
    assert client.call_count == 1


@pytest.mark.asyncio
async def test_compact_transcript_still_overflow_increments_streak() -> None:
    """summary + tail 仍 ≥ compact_threshold → 算结构性失败。"""
    t = _make_transcript_with_n_turns(5)
    # client 返回一个非常长的 summary, 让 post_compact_view_tokens 仍 >= threshold
    client = _FakeClient(summary="x" * 10**5)

    new_parts, stats = await compact_transcript(
        transcript=t,
        client=client,
        tail_budget_tokens=80,
        compact_threshold_tokens=100,  # 阈值故意低: 长 summary 必然超
        failure_streak_max=3,
        prior_streak=0,
    )

    assert stats.noop is False  # 实际换了 head
    assert len(new_parts) == 2
    assert stats.still_overflow is True
    assert stats.streak_after == 1


@pytest.mark.asyncio
async def test_compact_transcript_llm_failure_does_not_increment_streak() -> None:
    """spec §4.4: LLM 错误/取消不视为结构性失败 — streak 不增, 异常上抛。

    streak 由调用者(react._route_compact / repl._run_compact_now)在异常路径
    维持原值, runner 抛异常表示"这次没数据可写"; 不在异常里塞 stats。
    """
    t = _make_transcript_with_n_turns(5)

    class _Boom:
        async def summarize(self, *args, **kwargs):
            raise RuntimeError("LLM 5xx")

    with pytest.raises(RuntimeError, match="LLM 5xx"):
        await compact_transcript(
            transcript=t,
            client=_Boom(),
            tail_budget_tokens=80,
            failure_streak_max=3,
            prior_streak=2,
        )


# =========================================================================
# CompactStats schema 测试 (Task 3 期保留)
# =========================================================================


def test_compact_stats_is_frozen() -> None:
    """CompactStats 必须 frozen, 避免 state reducer 后被改。"""
    s = CompactStats(
        replaced_count=0,
        appended_summary_id=None,
        tokens_before=0,
        tokens_after=0,
    )
    with pytest.raises((TypeError, ValueError)):
        s.noop = True  # type: ignore[misc]


def test_compact_stats_new_fields_default():
    """新增观测字段必须有合理默认, 旧调用点不传也能构造。"""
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
    from pydantic import ValidationError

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


@pytest.mark.asyncio
async def test_compact_transcript_accepts_calibration_kw() -> None:
    """compact_transcript 加 calibration keyword param,不抛 TypeError。"""
    from agent_lg.compaction.runner import compact_transcript
    from agent_lg.llm.client import SummaryResult
    from agent_lg.transcript.parts import UserText

    class _Client:
        async def summarize(self, **kwargs):
            return SummaryResult(text="x", output_tokens=None)

    transcript = [UserText(content="hi")]
    new_parts, stats = await compact_transcript(
        transcript=transcript,
        client=_Client(),
        tail_budget_tokens=8000,
        prior_streak=0,
        calibration=1.4,
    )
    # split=0 → noop=head_empty,我们关心 calibration 参数被接受
    assert stats.noop is True


@pytest.mark.asyncio
async def test_compact_transcript_accepts_tools_schema_text() -> None:
    """compact_transcript 应接受 tools_schema_text 参数不抛(签名 smoke)。"""
    from agent_lg.compaction.runner import compact_transcript
    from agent_lg.transcript.parts import UserText

    class _StubClient:
        async def summarize(self, **_kw: Any) -> Any:
            raise AssertionError("should not be called for empty transcript")
        async def call(self, **_kw: Any) -> Any:
            raise AssertionError("should not be called")

    new_parts, stats = await compact_transcript(
        transcript=[UserText(content="hi")],
        client=_StubClient(),  # type: ignore[arg-type]
        tail_budget_tokens=10_000,
        compact_threshold_tokens=0,
        calibration=1.0,
        tools_schema_text='[{"name":"x"}]',
    )
    assert new_parts == []  # 单一 user, view 塞得下 → head_empty
    assert stats.noop is True
