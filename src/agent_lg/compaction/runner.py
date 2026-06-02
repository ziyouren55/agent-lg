"""compact 主流程：head → LLM → summary AssistantText + Compaction 锚点。"""
from __future__ import annotations

from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from agent_lg.compaction.estimate import estimate_chars
from agent_lg.compaction.prompt import build_summary_system_prompt
from agent_lg.config.settings import get_settings
from agent_lg.llm.compat import prepare_messages
from agent_lg.transcript.derive import parts_to_messages
from agent_lg.transcript.parts import AssistantText, Compaction, Part


class CompactStats(BaseModel):
    """单次压缩的统计；写进 compact_events 走 operator.add reducer。"""
    model_config = ConfigDict(frozen=True)

    success: bool
    trigger: Literal["auto", "manual"]
    chars_before: int
    chars_after: int
    error_message: str = ""


async def compact_transcript(
    transcript: list[Part],
    *,
    llm: BaseChatModel,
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
    head_messages = prepare_messages(
        parts_to_messages(head),
        provider=get_settings().llm_provider,
    )
    request_messages = [
        SystemMessage(content=system_prompt),
        *head_messages,
        HumanMessage(content="请按模板输出摘要。"),
    ]

    try:
        response = await llm.ainvoke(request_messages)
    except Exception as e:  # noqa: BLE001 — runner 必须吞所有异常
        return [], CompactStats(
            success=False,
            trigger=trigger,
            chars_before=chars_before,
            chars_after=chars_before,
            error_message=str(e),
        )

    summary_text = (response.content or "").strip()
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
