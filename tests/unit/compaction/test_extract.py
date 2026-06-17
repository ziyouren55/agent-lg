"""tests for extract_old_summary — 从物理 head 抽老摘要。

三 fixture:
1. 首次压缩 head(无 Compaction 锚点) → (None, head 视图原样)
2. 第二次起 head(含 is_summary AssistantText + Compaction 锚点) → (summary 文本, head_clean)
3. 非 is_summary 的普通 AssistantText 不被当做老摘要
"""

from __future__ import annotations

from agent_lg.compaction.extract import extract_old_summary
from agent_lg.transcript.parts import (
    AssistantText,
    Compaction,
    ToolCall,
    ToolResult,
    TurnEnd,
    UserText,
)


def _user(text: str = "user msg") -> UserText:
    return UserText(content=text)


def _assistant(text: str = "reply") -> AssistantText:
    return AssistantText(content=text)


def _summary_part(text: str) -> AssistantText:
    return AssistantText(content=text, metadata={"is_summary": True})


def test_first_time_no_anchor_returns_none_and_full_view() -> None:
    """首次压缩:head 无 Compaction → 返 (None, head 原样投影)。"""
    head = [_user("q1"), _assistant("a1"), _user("q2"), _assistant("a2")]
    summary_text, head_clean = extract_old_summary(head)
    assert summary_text is None
    assert len(head_clean) == 4


def test_second_time_returns_summary_text_and_clean_head() -> None:
    """第二次起:head 含老 summary + Compaction 锚点。

    老对话原文被 filter_compacted 剥离,head_clean 不含老对话、不含 summary 自身、不含锚点。
    """
    old_convo = [_user("old question"), _assistant("old answer")]
    new_part = _user("new question after compaction")
    old_summary = _summary_part("## 目标\n之前的目标")
    anchor = Compaction(tail_start_id=new_part.id, trigger="auto")
    head = [*old_convo, old_summary, anchor, new_part]

    summary_text, head_clean = extract_old_summary(head)

    assert summary_text == "## 目标\n之前的目标"
    # head_clean 不含旧对话原文
    old_ids = {p.id for p in old_convo}
    assert all(p.id not in old_ids for p in head_clean)
    # head_clean 不含 old_summary 自身
    assert all(p.id != old_summary.id for p in head_clean)
    # head_clean 不含 Compaction 锚点
    assert not any(isinstance(p, Compaction) for p in head_clean)
    # head_clean 包含 new_part
    assert any(p.id == new_part.id for p in head_clean)


def test_non_summary_assistant_not_treated_as_summary() -> None:
    """普通 AssistantText(无 is_summary metadata)不被当做老摘要。"""
    head = [_user("q"), _assistant("normal reply without is_summary")]
    summary_text, _ = extract_old_summary(head)
    assert summary_text is None


def test_empty_head_returns_none_and_empty() -> None:
    """空 head → (None, [])。"""
    summary_text, head_clean = extract_old_summary([])
    assert summary_text is None
    assert head_clean == []
