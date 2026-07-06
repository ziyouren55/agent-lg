"""compact 主流程：head → LLM → summary AssistantText + Compaction 锚点。

方向 4 (Task 5) 重写:
- 入参用 tail_budget_tokens (取代旧 preserve_recent_chars)
- pick_split_point 在 view 上算切点; split==0 → head_empty noop;
  split==len(view) → tail_too_large noop
- 调 LLM summarize head, 拼 summary AssistantText + Compaction 锚点
- 压后再算 view tokens 与 compact_threshold_tokens 比较 → still_overflow
- streak: 结构性失败(noop / still_overflow)+1; 成功且非 still_overflow → 0;
  LLM 失败抛异常(streak 由 caller 维持)

返回 (new_parts, stats):
- noop / still_overflow / 成功:都返回 stats; 成功还附 [summary, anchor]
- LLM 异常:抛 CompactionError(空 summary) 或上抛 LLMClient 自身异常, 不返回 stats
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from agent_lg.compaction.estimate import estimate_tokens
from agent_lg.compaction.extract import extract_old_summary
from agent_lg.compaction.policy import pick_split_point
from agent_lg.compaction.prompt import build_summary_system_prompt
from agent_lg.context.prune import prune_parts_for_llm
from agent_lg.errors import CompactionError
from agent_lg.llm.client import LLMClient
from agent_lg.transcript import Transcript
from agent_lg.transcript.parts import AssistantText, Compaction, Part, TurnEnd


class CompactStats(BaseModel):
    """单次压缩的统计；写进 compact_events 走 operator.add reducer。

    方向 4 (Task 3+5) schema: 完全 token-based, 不再保留方向 3 的
    success/trigger/chars_*/error_message 旧字段(已无读者)。
    """
    model_config = ConfigDict(frozen=True)

    # token-based 调用面
    replaced_count: int = 0
    appended_summary_id: str | None = None
    tokens_before: int = 0
    tokens_after: int = 0

    # 观测字段
    noop: bool = False
    noop_reason: Literal["head_empty", "tail_too_large"] | None = None
    kept_turns: int = 0
    kept_steps: int = 0
    tail_tokens: int = 0
    tail_budget_tokens: int | None = None
    summary_output_tokens: int | None = None
    post_compact_view_tokens: int = 0
    still_overflow: bool = False
    streak_after: int = 0
    breaker_tripped: bool = False

    # 方向 7:mode B 递归摘要
    has_prior_summary: bool = False
    old_summary_chars: int = 0
    # 方向 5:transient 截断(Task 7 写入)
    head_tool_results_truncated: int = 0
    head_chars_saved_for_summary: int = 0


def _estimate_view_tokens(
    parts: list[Part],
    calibration: float = 1.0,
    tools_schema_text: str | None = None,
    system_prompt_text: str | None = None,
) -> int:
    return estimate_tokens(
        parts,
        calibration=calibration,
        tools_schema_text=tools_schema_text,
        system_prompt_text=system_prompt_text,
    ).tokens


def _count_turns_and_steps(parts: list[Part]) -> tuple[int, int]:
    """tail 段里整 turn 数 (以 TurnEnd 划界) 与 step 数 (粗略=非 TurnEnd part 计 1)。"""
    turns = sum(1 for p in parts if isinstance(p, TurnEnd))
    steps = sum(1 for p in parts if not isinstance(p, TurnEnd))
    return turns, steps


async def compact_transcript(
    *,
    transcript: list[Part],
    client: LLMClient,
    tail_budget_tokens: int,
    compact_threshold_tokens: int = 0,
    failure_streak_max: int = 3,
    prior_streak: int = 0,
    tail_candidate_turns: int = 2,
    summary_max_chars: int = 4000,
    tool_output_max_chars_for_llm: int = 2000,
    protected_tools_for_llm: frozenset[str] = frozenset({"task_write"}),
    calibration: float = 1.0,
    tools_schema_text: str | None = None,
    system_prompt_text: str | None = None,
    trigger: Literal["auto", "manual"] = "auto",
) -> tuple[list[Part], CompactStats]:
    """方向 4 主流程。

    1. pick_split_point 在 view 上算切点;
    2. split==0 → head_empty noop;
    3. split==len(view) → tail_too_large noop;
    4. 否则 LLM summarize head 段, 返回 [summary AssistantText, Compaction 锚点];
    5. 压后再 estimate, 与 threshold 比对得 still_overflow;
    6. streak: 结构性失败 +1, 成功且非 still_overflow → 0, LLM 失败抛异常不写 stats。

    返回:
      - new_parts: 成功路径 [summary, anchor]; noop 路径 []
      - stats: 始终返回(LLM 异常时抛, 不返回)
    """
    view = Transcript.from_parts(transcript).filter_compacted().parts
    tokens_before = _estimate_view_tokens(view, calibration, tools_schema_text, system_prompt_text)

    # 切点(在 view 上): pick_split_point 内部自己 filter_compacted, 我们传物理 transcript
    # 但要拿 view 长度做 split == len(view) 判定。
    # pick_split_point 返回:
    #   0           → view 全装得下 (head_empty)
    #   len(transcript) → 末 step 都装不下 (tail_too_large)
    #   其他        → 物理 split 索引
    # 注意:返回 len(transcript) 而不是 len(view), 因为映射结果要落到物理索引。
    # 这里用"split == len(transcript) 等价于 tail_too_large"判定。
    split_physical = pick_split_point(
        transcript,
        tail_budget_tokens=tail_budget_tokens,
        tail_candidate_turns=tail_candidate_turns,
        calibration=calibration,
        tools_schema_text=tools_schema_text,
        system_prompt_text=system_prompt_text,
    )

    # noop 分支
    if split_physical == 0:
        # spec §4.4: head_empty 是上游误判, 不计 streak (streak_after 等于入参 streak)
        new_streak = prior_streak
        return [], CompactStats(
            replaced_count=0,
            appended_summary_id=None,
            tokens_before=tokens_before,
            tokens_after=tokens_before,
            noop=True,
            noop_reason="head_empty",
            tail_budget_tokens=tail_budget_tokens,
            post_compact_view_tokens=tokens_before,
            streak_after=new_streak,
            breaker_tripped=new_streak >= failure_streak_max,
        )
    if split_physical >= len(transcript):
        new_streak = prior_streak + 1
        return [], CompactStats(
            replaced_count=0,
            appended_summary_id=None,
            tokens_before=tokens_before,
            tokens_after=tokens_before,
            noop=True,
            noop_reason="tail_too_large",
            tail_budget_tokens=tail_budget_tokens,
            post_compact_view_tokens=tokens_before,
            streak_after=new_streak,
            breaker_tripped=new_streak >= failure_streak_max,
        )

    # 正常压缩
    head = transcript[:split_physical]
    tail = transcript[split_physical:]
    kept_turns, kept_steps = _count_turns_and_steps(tail)
    tail_tokens = _estimate_view_tokens(tail, calibration, tools_schema_text, system_prompt_text)

    # 方向 7:抽老摘要 + filter_compacted 剥老对话原文
    old_summary_text, head_clean = extract_old_summary(head)

    # head_clean 为空 → noop=head_empty 早退(生产不可达,但防御性检查)
    if not head_clean:
        new_streak = prior_streak  # head_empty 不增 streak
        return [], CompactStats(
            replaced_count=0,
            appended_summary_id=None,
            tokens_before=tokens_before,
            tokens_after=tokens_before,
            noop=True,
            noop_reason="head_empty",
            tail_budget_tokens=tail_budget_tokens,
            post_compact_view_tokens=tokens_before,
            streak_after=new_streak,
            breaker_tripped=new_streak >= failure_streak_max,
            has_prior_summary=old_summary_text is not None,
            old_summary_chars=len(old_summary_text or ""),
        )

    system_prompt = build_summary_system_prompt(max_chars=summary_max_chars, old_summary=old_summary_text)
    # 方向 5:Part 层 prune,keep_turns=0 全截不留近端豁免
    head_truncated, prune_stats = prune_parts_for_llm(
        head_clean,
        keep_turns=0,
        tool_output_max_chars=tool_output_max_chars_for_llm,
        protected_tools=protected_tools_for_llm,
    )
    # LLM 失败直接抛 (spec §4.4: 不计 streak, 由 caller 在异常路径维持原值)
    summary_result = await client.summarize(
        system=system_prompt,
        messages=Transcript.from_parts(head_truncated).to_messages(),
        trailing_user_prompt="请按模板输出摘要。",
    )
    summary_text = (summary_result.text or "").strip()
    if not summary_text:
        # 空 summary 视为 LLM 结构性失败 — 抛 CompactionError, 不计 streak
        raise CompactionError("LLM returned empty summary")

    summary = AssistantText(
        content=summary_text,
        metadata={"is_summary": True},
    )
    anchor = Compaction(
        tail_start_id=tail[0].id,
        trigger=trigger,
    )
    new_parts: list[Part] = [summary, anchor]
    replaced_count = len(head)

    # 压后体检: 模拟 transcript + new_parts 的最新 view
    post_transcript = transcript + new_parts
    post_view = Transcript.from_parts(post_transcript).filter_compacted().parts
    post_tokens = _estimate_view_tokens(post_view, calibration, tools_schema_text, system_prompt_text)
    still_overflow = (
        compact_threshold_tokens > 0 and post_tokens >= compact_threshold_tokens
    )

    new_streak = (prior_streak + 1) if still_overflow else 0
    stats = CompactStats(
        replaced_count=replaced_count,
        appended_summary_id=summary.id,
        tokens_before=tokens_before,
        tokens_after=post_tokens,
        noop=False,
        kept_turns=kept_turns,
        kept_steps=kept_steps,
        tail_tokens=tail_tokens,
        tail_budget_tokens=tail_budget_tokens,
        summary_output_tokens=summary_result.output_tokens,
        post_compact_view_tokens=post_tokens,
        still_overflow=still_overflow,
        streak_after=new_streak,
        breaker_tripped=new_streak >= failure_streak_max,
        has_prior_summary=old_summary_text is not None,
        old_summary_chars=len(old_summary_text or ""),
        head_tool_results_truncated=prune_stats.truncated_tool_messages,
        head_chars_saved_for_summary=prune_stats.chars_saved,
    )
    return new_parts, stats
