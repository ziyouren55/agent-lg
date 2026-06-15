"""compact 触发判定 + 切点选择。"""
from __future__ import annotations

from agent_lg.compaction.policy import pick_split_point, should_compact
from agent_lg.transcript import UserText


def _msg(content: str) -> UserText:
    return UserText(content=content)


def test_should_compact_uses_real_tokens_when_available() -> None:
    """last_input_tokens > 0 时优先用真实 token，不看 transcript chars。"""
    transcript = [_msg("a")]  # chars 极少
    assert should_compact(
        last_input_tokens=110_000,
        transcript=transcript,
        threshold_tokens=108_000,
    ) is True


def test_should_compact_below_threshold_with_real_tokens() -> None:
    transcript = [_msg("a" * 1_000_000)]  # chars 巨大,但 token 路径胜出
    assert should_compact(
        last_input_tokens=50_000,
        transcript=transcript,
        threshold_tokens=108_000,
    ) is False


def test_should_compact_falls_back_to_chars_when_tokens_zero() -> None:
    """last_input_tokens=0 → 走 chars/4 降级。

    estimate_chars(transcript) 累加 UserText.content 长度。
    构造 chars=440 → //4 = 110 → 触发线 100。
    """
    transcript = [_msg("a" * 440)]
    assert should_compact(
        last_input_tokens=0,
        transcript=transcript,
        threshold_tokens=100,
    ) is True


def test_should_compact_chars_fallback_below_threshold() -> None:
    transcript = [_msg("a" * 100)]  # chars=100, //4=25 < 100
    assert should_compact(
        last_input_tokens=0,
        transcript=transcript,
        threshold_tokens=100,
    ) is False


def test_should_compact_negative_threshold_always_triggers() -> None:
    """小窗口模型 effective_window - buffer < 0 时,触发线为负 → 任何 token 都触发。"""
    assert should_compact(
        last_input_tokens=10,
        transcript=[],
        threshold_tokens=-4_000,
    ) is True


def test_should_compact_at_exact_threshold_triggers() -> None:
    """边界:last_input_tokens 恰等于 threshold → True (>=)。"""
    assert should_compact(
        last_input_tokens=108_000,
        transcript=[],
        threshold_tokens=108_000,
    ) is True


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
