"""compact 触发判定 + 切点选择。"""
from __future__ import annotations

from agent_lg.compaction.policy import pick_split_point, should_compact
from agent_lg.transcript import AssistantText, UserText


def _msg(content: str) -> UserText:
    return UserText(content=content)


def test_should_compact_below_threshold_false() -> None:
    transcript = [_msg("a" * 100)]
    assert should_compact(transcript, trigger_chars=200) is False


def test_should_compact_above_threshold_true() -> None:
    transcript = [_msg("a" * 300)]
    assert should_compact(transcript, trigger_chars=200) is True


def test_should_compact_at_threshold_false() -> None:
    """边界：恰等于 trigger 不触发（严格大于）。"""
    transcript = [_msg("a" * 200)]
    assert should_compact(transcript, trigger_chars=200) is False


def test_should_compact_empty_false() -> None:
    assert should_compact([], trigger_chars=10) is False


def test_pick_split_point_empty_returns_zero() -> None:
    assert pick_split_point([], preserve_chars=100) == 0


def test_pick_split_point_short_returns_zero() -> None:
    """整个 transcript 都不到 preserve：什么都不压（split=0 表示 tail 是整个）。"""
    transcript = [_msg("a" * 50)]
    assert pick_split_point(transcript, preserve_chars=100) == 0


def test_pick_split_point_keeps_recent_until_budget_filled() -> None:
    """从右往左累加，第一个让累加 >= preserve 的左边界就是 split。"""
    parts = [_msg("a" * 50) for _ in range(10)]  # 总共 500 字
    # preserve=120：从右起累加 50,100,150 → idx=7（保留最后 3 条 = 150 字）
    split = pick_split_point(parts, preserve_chars=120)
    assert split == 7
    # 保留尾部字数：(10-7) * 50 = 150 >= 120


def test_pick_split_point_preserve_exact_match() -> None:
    """累加恰等于 preserve：那条也包进 tail。"""
    parts = [_msg("a" * 50) for _ in range(4)]  # 总 200
    split = pick_split_point(parts, preserve_chars=100)
    assert split == 2  # 保留最后 2 条 = 100 字
