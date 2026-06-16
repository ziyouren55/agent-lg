"""compact 触发判定 + 切点选择。"""
from __future__ import annotations

from agent_lg.compaction.policy import pick_split_point, should_compact
from agent_lg.transcript import (
    AssistantText,
    Compaction,
    StepStart,
    ToolCall,
    ToolResult,
    TurnEnd,
    UserText,
)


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


# ----- pick_split_point 新签名测试 -----

def _turn(user_chars: int, asst_chars: int) -> list:
    """造一个最简 turn: UserText + StepStart + AssistantText + TurnEnd。"""
    return [
        UserText(content="u" * user_chars),
        StepStart(),
        AssistantText(content="a" * asst_chars),
        TurnEnd(reason="normal"),
    ]


def test_pick_split_point_empty_returns_zero() -> None:
    """空 transcript → 0(view 也空,走 head_empty 分支返 len(transcript)=0)。"""
    assert pick_split_point([], tail_budget_tokens=8_000) == 0


def test_pick_split_point_view_under_budget_returns_zero() -> None:
    """整张 view 远低于 budget → split_idx=0 (head_empty)。"""
    transcript = _turn(100, 100)  # ~50 tokens
    # 整体 ~50 tokens,远低于 8_000 budget
    assert pick_split_point(transcript, tail_budget_tokens=8_000) == 0


def test_pick_split_point_two_full_turns_fit() -> None:
    """末两个 turn 各 ~1K tokens, budget=8K → tail = 末两 turn → split_idx 落第 2 个 turn 起点(因为只看末 2 turn)。

    transcript = [turn0(big), turn1(small), turn2(small)]
    candidates = 末 2 turn = [turn1, turn2]
    粗加 turn2 OK → 加 turn1 OK → 停, tail=[turn1, turn2]
    split_idx = turn1 起点的物理 index
    """
    big = _turn(40_000, 40_000)         # ~20K tokens
    small1 = _turn(2_000, 2_000)        # ~1K tokens
    small2 = _turn(2_000, 2_000)        # ~1K tokens
    transcript = big + small1 + small2

    split = pick_split_point(
        transcript,
        tail_budget_tokens=8_000,
        tail_candidate_turns=2,
    )
    # split_idx 应落 small1 的 UserText 起点
    expected_split = len(big)
    assert split == expected_split


def test_pick_split_point_last_turn_overflows_step_split() -> None:
    """末 turn 整个撑不下 budget,但 turn 内末尾若干 step 可以塞 → 细粒度切。

    构造: 末 turn 有 3 个 step,tokens 约 [5K, 10K, 1K],budget=8K
    倒序加 step3(1K)OK → 加 step2(10K)撑不下停 → kept_steps=1
    split_idx 应落在末 turn 内 step3 的 StepStart 索引位置
    """
    head_turn = _turn(40_000, 40_000)   # 老 turn

    # 末 turn 三个 step:每 step = StepStart + AssistantText + ToolCall + ToolResult
    last_turn_user = UserText(content="last user msg")
    step1 = [
        StepStart(),
        AssistantText(content="x" * 100),
        ToolCall(tool_call_id="c1", tool_name="t", args={}),
        ToolResult(tool_call_id="c1", tool_name="t", content="r" * 20_000),  # ~5K tokens
    ]
    step2 = [
        StepStart(),
        AssistantText(content="x" * 100),
        ToolCall(tool_call_id="c2", tool_name="t", args={}),
        ToolResult(tool_call_id="c2", tool_name="t", content="r" * 40_000),  # ~10K tokens
    ]
    step3 = [
        StepStart(),
        AssistantText(content="x" * 100),
        ToolCall(tool_call_id="c3", tool_name="t", args={}),
        ToolResult(tool_call_id="c3", tool_name="t", content="r" * 4_000),   # ~1K tokens
    ]
    last_turn_end = TurnEnd(reason="normal")
    transcript = head_turn + [last_turn_user] + step1 + step2 + step3 + [last_turn_end]

    split = pick_split_point(
        transcript,
        tail_budget_tokens=8_000,
        tail_candidate_turns=2,
    )
    # tail 应该从 step3 的 StepStart 起,即倒数第 5 个元素 (StepStart of step3)
    # transcript[-5] 应是 step3[0] (StepStart)
    assert isinstance(transcript[split], StepStart)
    # 验证 tail 不包含 step1/step2 的 ToolResult
    tail = transcript[split:]
    big_results = [
        p for p in tail
        if isinstance(p, ToolResult) and len(p.content) > 10_000
    ]
    assert big_results == [], "tail 不该包含撑不下的 ToolResult"


def test_pick_split_point_first_step_too_large_returns_len() -> None:
    """末 turn 第 1 个 step 就撑不下 budget → 返回 len(transcript) (tail_too_large)。"""
    head_turn = _turn(40_000, 40_000)
    last_turn_user = UserText(content="last user")
    huge_step = [
        StepStart(),
        AssistantText(content="x" * 100),
        ToolCall(tool_call_id="c1", tool_name="t", args={}),
        ToolResult(tool_call_id="c1", tool_name="t", content="r" * 100_000),  # ~25K tokens
    ]
    last_turn_end = TurnEnd(reason="normal")
    transcript = head_turn + [last_turn_user] + huge_step + [last_turn_end]

    split = pick_split_point(
        transcript,
        tail_budget_tokens=8_000,
        tail_candidate_turns=2,
    )
    assert split == len(transcript)


def test_pick_split_point_respects_tail_candidate_turns_limit() -> None:
    """tail_candidate_turns=1 → 即便 budget 还能塞,也只看末 1 个 turn。"""
    t1 = _turn(2_000, 2_000)
    t2 = _turn(2_000, 2_000)
    t3 = _turn(2_000, 2_000)
    transcript = t1 + t2 + t3

    split = pick_split_point(
        transcript,
        tail_budget_tokens=8_000,
        tail_candidate_turns=1,
    )
    # 只看 t3,所以 split 应落 t3 的 UserText 起点
    expected_split = len(t1) + len(t2)
    assert split == expected_split


def test_pick_split_point_with_old_compaction_anchor() -> None:
    """transcript 含老 Compaction 锚点 → filter_compacted 剥离, 算法只看新部分。"""
    # 老对话 + 老 summary + 老 Compaction(指向 new_user.id)
    old_user = UserText(content="o" * 50_000)
    old_summary = AssistantText(
        content="老摘要", metadata={"is_summary": True}
    )
    new_user = UserText(content="n" * 100)
    new_step_start = StepStart()
    new_asst = AssistantText(content="n" * 100)
    new_turn_end = TurnEnd(reason="normal")
    anchor = Compaction(tail_start_id=new_user.id, trigger="auto")

    # 物理形态: [old_user, old_summary, anchor, new_user, ...]
    transcript = [old_user, old_summary, anchor, new_user, new_step_start, new_asst, new_turn_end]

    split = pick_split_point(
        transcript,
        tail_budget_tokens=8_000,
        tail_candidate_turns=2,
    )
    # view = [old_summary, new_user, new_step_start, new_asst, new_turn_end]
    # view 内只有一个 turn (new_user 起 - new_turn_end), 总 ~50 tokens, 远低于 8K
    # → split_idx=0 (head_empty)
    assert split == 0


def test_pick_split_point_returns_physical_index_not_view_index() -> None:
    """split_idx 是物理索引, 不是 view 索引。

    构造老锚点 + 末末 2 turn 都是小 turn 都能塞 → tail 应该是物理上的"最后 N 个 turn",
    且 split_idx 必须能让 transcript[split_idx:] 取出正确的物理 tail。
    """
    old_user = UserText(content="o" * 200_000)        # 50K tokens
    old_summary = AssistantText(
        content="老摘要" * 100, metadata={"is_summary": True}
    )
    # turn1 是 new 区域的"老 turn"(view 上算第 1 个 turn,物理上跟在 anchor 后)
    # turn2 / turn3 是末 2 turn
    turn1_user = UserText(content="t1" * 5_000)        # ~2.5K tokens
    turn1 = [
        turn1_user, StepStart(),
        AssistantText(content="r1"),
        TurnEnd(reason="normal"),
    ]
    turn2 = _turn(2_000, 2_000)
    turn3 = _turn(2_000, 2_000)
    anchor = Compaction(tail_start_id=turn1_user.id, trigger="auto")
    transcript = [old_user, old_summary, anchor] + turn1 + turn2 + turn3

    split = pick_split_point(
        transcript,
        tail_budget_tokens=8_000,
        tail_candidate_turns=2,
    )
    # candidates = 末 2 turn = [turn2, turn3], 总 ~2K tokens 远低于 budget
    # tail = [turn2, turn3]
    expected_split = 3 + len(turn1)  # 跳过老锚点 + turn1
    assert split == expected_split
    # 验证 tail 第一个 part 是 turn2[0] (UserText)
    assert transcript[split] is turn2[0]
