"""compact 主流程：head → LLM → summary AssistantText + Compaction 锚点。"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from agent_lg.compaction.estimate import estimate_chars
from agent_lg.compaction.prompt import build_summary_system_prompt
from agent_lg.llm.client import LLMClient
from agent_lg.transcript import Transcript
from agent_lg.transcript.parts import AssistantText, Compaction, Part


class CompactStats(BaseModel):
    """单次压缩的统计；写进 compact_events 走 operator.add reducer。

    方向 4 扩展观测字段 (Task 3): 给 runner / render / _route_compact 暴露
    切点产物、压后体检与熔断器状态。Task 5 之前所有新字段均默认值, 仅 schema 扩展。
    """
    model_config = ConfigDict(frozen=True)

    # 方向 3 老字段: 原 success/trigger/chars_* 路径, Task 5 起会被新路径替换,
    # 暂时给默认值避免新构造方式 (replaced_count=0, ...) 触发 missing-field 校验。
    success: bool = False
    trigger: Literal["auto", "manual"] = "auto"
    chars_before: int = 0
    chars_after: int = 0
    error_message: str = ""

    # 方向 4 新增: token-based 调用面 (Task 5 在 compact_transcript 内填值)
    replaced_count: int = 0
    appended_summary_id: str | None = None
    tokens_before: int = 0
    tokens_after: int = 0

    # 方向 4 新增观测字段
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


async def compact_transcript(
    transcript: list[Part],
    *,
    client: LLMClient,
    split_idx: int,
    trigger: Literal["auto", "manual"],
    summary_max_chars: int,
) -> tuple[list[Part], CompactStats]:
    """压缩 transcript[:split_idx]，返回要追加的两条 Part + 统计。

    - 失败（split=0 / LLM 抛错）：返回 ([], CompactStats(success=False, ...))
    - 成功：返回 ([summary_assistant_text, compaction_anchor], stats)
    """
    chars_before = estimate_chars(transcript)

    if split_idx <= 0 or split_idx > len(transcript):
        return [], CompactStats(
            success=False,
            trigger=trigger,
            chars_before=chars_before,
            chars_after=chars_before,
            error_message="nothing to compact (split_idx out of range)",
        )

    head = transcript[:split_idx]
    tail = transcript[split_idx:]
    if not head or not tail:
        return [], CompactStats(
            success=False,
            trigger=trigger,
            chars_before=chars_before,
            chars_after=chars_before,
            error_message="nothing to compact (head or tail empty)",
        )

    system_prompt = build_summary_system_prompt(max_chars=summary_max_chars)

    try:
        summary_text = await client.summarize(
            system=system_prompt,
            messages=Transcript.from_parts(head).to_messages(),
            trailing_user_prompt="请按模板输出摘要。",
        )
    except Exception as e:  # noqa: BLE001 — runner 必须吞所有异常
        return [], CompactStats(
            success=False,
            trigger=trigger,
            chars_before=chars_before,
            chars_after=chars_before,
            error_message=str(e),
        )

    if not summary_text:
        return [], CompactStats(
            success=False,
            trigger=trigger,
            chars_before=chars_before,
            chars_after=chars_before,
            error_message="LLM returned empty summary",
        )

    summary = AssistantText(
        content=summary_text,
        metadata={"is_summary": True},
    )
    anchor = Compaction(
        tail_start_id=tail[0].id,
        trigger=trigger,
    )

    chars_after = estimate_chars([summary, *tail])
    stats = CompactStats(
        success=True,
        trigger=trigger,
        chars_before=chars_before,
        chars_after=chars_after,
    )
    return [summary, anchor], stats
