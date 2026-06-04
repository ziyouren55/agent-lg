"""filter_compacted：投影前按最近 Compaction 锚点裁掉头部。"""
from __future__ import annotations

from agent_lg.transcript import (
    AssistantText,
    Compaction,
    Transcript,
    UserText,
)
from agent_lg.transcript.parts import StepStart, ToolCall, ToolResult


def test_no_compaction_returns_input_unchanged() -> None:
    transcript = [UserText(content="q"), AssistantText(content="a")]
    out = Transcript.from_parts(transcript).filter_compacted().parts
    assert out == transcript


def test_empty_returns_empty() -> None:
    assert Transcript.from_parts([]).filter_compacted().parts == []


def test_single_compaction_keeps_summary_plus_tail() -> None:
    u1 = UserText(content="q1")
    a1 = AssistantText(content="a1")
    tail_user = UserText(content="q2")
    tail_assistant = AssistantText(content="a2")
    summary = AssistantText(content="## 目标\nx", metadata={"is_summary": True})
    anchor = Compaction(tail_start_id=tail_user.id)
    transcript = [u1, a1, tail_user, tail_assistant, summary, anchor]

    out = Transcript.from_parts(transcript).filter_compacted().parts
    assert out == [summary, tail_user, tail_assistant]


def test_summary_without_metadata_flag_not_picked() -> None:
    """普通 AssistantText（没 is_summary）不会被当 summary。"""
    u1 = UserText(content="q1")
    a1 = AssistantText(content="a1")  # 没 metadata
    tail = UserText(content="q2")
    anchor = Compaction(tail_start_id=tail.id)
    transcript = [u1, a1, tail, anchor]

    out = Transcript.from_parts(transcript).filter_compacted().parts
    # 没找到 summary，只返回 tail
    assert out == [tail]


def test_picks_latest_compaction_when_multiple() -> None:
    """两次压缩：用最近那次的锚点。老 summary/anchor 物理上还在，但被新锚点跳过。"""
    u1 = UserText(content="q1")
    a1 = AssistantText(content="a1")
    mid = UserText(content="q-mid")
    summary1 = AssistantText(content="老 summary", metadata={"is_summary": True})
    anchor1 = Compaction(tail_start_id=mid.id)
    tail = UserText(content="q-tail")
    summary2 = AssistantText(content="新 summary", metadata={"is_summary": True})
    anchor2 = Compaction(tail_start_id=tail.id)
    transcript = [u1, a1, mid, summary1, anchor1, tail, summary2, anchor2]

    out = Transcript.from_parts(transcript).filter_compacted().parts
    assert out == [summary2, tail]


def test_corrupted_tail_start_id_returns_original() -> None:
    """tail_start_id 找不到对应 Part：防御性返回原列表。"""
    u1 = UserText(content="q1")
    anchor = Compaction(tail_start_id="nonexistent-id")
    transcript = [u1, anchor]

    out = Transcript.from_parts(transcript).filter_compacted().parts
    assert out == transcript


def test_other_part_types_in_tail_pass_through() -> None:
    """tail 里有 ToolCall/ToolResult/StepStart 等其他类型，filter 不分类型直接保留。"""
    u1 = UserText(content="q-old")
    tail_step = StepStart()
    tail_assistant = AssistantText(content="thinking")
    tail_tc = ToolCall(tool_call_id="1", tool_name="read_file", args={})
    tail_tr = ToolResult(
        tool_call_id="1", tool_name="read_file", content="ok", status="ok"
    )
    summary = AssistantText(content="s", metadata={"is_summary": True})
    anchor = Compaction(tail_start_id=tail_step.id)
    transcript = [u1, tail_step, tail_assistant, tail_tc, tail_tr, summary, anchor]

    out = Transcript.from_parts(transcript).filter_compacted().parts
    assert out == [summary, tail_step, tail_assistant, tail_tc, tail_tr]


def test_anchor_at_beginning_no_summary() -> None:
    """边界：transcript = [tail, anchor]，没 summary，只返回 [tail]。"""
    tail = UserText(content="q")
    anchor = Compaction(tail_start_id=tail.id)
    transcript = [tail, anchor]
    out = Transcript.from_parts(transcript).filter_compacted().parts
    assert out == [tail]


def test_new_turn_parts_after_anchor_included() -> None:
    """压缩后继续追加的新轮内容（anchor 之后）也要出现在投影里。

    真实 transcript 结构：
      [old_head, tail_parts..., summary, Compaction, new_turn_user, new_turn_ai, ...]
    filter_compacted 应返回：
      [summary, tail_parts..., new_turn_user, new_turn_ai, ...]
    """
    u1 = UserText(content="old-q")
    a1 = AssistantText(content="old-a")
    tail_u = UserText(content="tail-q")
    tail_a = AssistantText(content="tail-a")
    summary = AssistantText(content="摘要", metadata={"is_summary": True})
    anchor = Compaction(tail_start_id=tail_u.id)
    # 压缩后新一轮追加的内容
    new_u = UserText(content="new-q")
    new_a = AssistantText(content="new-a")
    transcript = [u1, a1, tail_u, tail_a, summary, anchor, new_u, new_a]

    out = Transcript.from_parts(transcript).filter_compacted().parts
    assert out == [summary, tail_u, tail_a, new_u, new_a]


def test_filter_does_not_mutate_input() -> None:
    tail = UserText(content="q")
    summary = AssistantText(content="s", metadata={"is_summary": True})
    anchor = Compaction(tail_start_id=tail.id)
    transcript = [UserText(content="q-old"), tail, summary, anchor]
    original = list(transcript)
    Transcript.from_parts(transcript).filter_compacted().parts
    assert transcript == original
