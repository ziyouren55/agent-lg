"""compact 触发判定 + 切点选择。"""
from __future__ import annotations

import json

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
    """last_input_tokens=0 → 走 estimate_tokens 降级。

    estimate_tokens 用 tiktoken 估算, calibration=1.0（default）。
    构造 chars=600 的 UserText → tiktoken 约 75 raw tokens * 1.0 = 75 tokens。
    阈值设 50,触发压缩。
    """
    transcript = [_msg("a" * 600)]
    assert should_compact(
        last_input_tokens=0,
        transcript=transcript,
        threshold_tokens=50,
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
    """tail_candidate_turns=1 → 只看末 1 个 turn,即便算上更早的 turn 还能塞下也不取。

    构造 view 总量 >> budget 让 view-fits 提前返回失效, 同时单 turn ≤ budget
    让 candidate-window 上限实际起作用: 总 ~10.5K > 5K budget, 单 turn ~3.5K ≤ 5K。
    """
    # 每 turn ~2.5K tokens (4K user chars + 4K asst chars, tiktoken + calibration=1.0)
    t1 = _turn(4_000, 4_000)   # ~3.5K tokens
    t2 = _turn(4_000, 4_000)   # ~3.5K tokens
    t3 = _turn(4_000, 4_000)   # ~3.5K tokens
    transcript = t1 + t2 + t3
    # view 总 ~10.5K tokens > 5K budget → 不会提前 return 0
    # tail_candidate_turns=1 → 只看 t3, t3 ~3.5K ≤ 5K → 整 turn 进 tail

    split = pick_split_point(
        transcript,
        tail_budget_tokens=5_000,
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


class TestPolicyCalibrationParam:
    """policy 函数接受 calibration keyword param,透传给 estimate_tokens。"""

    def test_should_compact_accepts_calibration_kw(self) -> None:
        """should_compact 加 calibration 参数,不抛 TypeError。"""
        from agent_lg.compaction.policy import should_compact
        from agent_lg.transcript.parts import UserText

        result = should_compact(
            last_input_tokens=0,
            transcript=[UserText(content="x" * 100)],
            threshold_tokens=1_000_000,
            calibration=1.4,
        )
        assert result is False

    def test_should_compact_calibration_changes_trigger(self) -> None:
        """同样 transcript,大 calibration 让估算 token 变大,触发。"""
        from agent_lg.compaction.policy import should_compact
        from agent_lg.transcript.parts import UserText

        transcript = [UserText(content="hello world " * 200)]
        threshold = 500

        low = should_compact(
            last_input_tokens=0,
            transcript=transcript,
            threshold_tokens=threshold,
            calibration=0.1,
        )
        high = should_compact(
            last_input_tokens=0,
            transcript=transcript,
            threshold_tokens=threshold,
            calibration=10.0,
        )
        assert low is False
        assert high is True

    def test_pick_split_point_accepts_calibration_kw(self) -> None:
        """pick_split_point 加 calibration 参数,不抛 TypeError。"""
        from agent_lg.compaction.policy import pick_split_point
        from agent_lg.transcript.parts import (
            AssistantText, ToolCall, ToolResult, TurnEnd, UserText,
        )

        transcript = []
        for i in range(3):
            transcript.extend([
                UserText(content=f"q{i}"),
                ToolCall(tool_call_id=f"c{i}", tool_name="read", args={}),
                ToolResult(tool_call_id=f"c{i}", tool_name="read", content=f"r{i}"),
                AssistantText(content=f"a{i}"),
                TurnEnd(),
            ])

        idx = pick_split_point(transcript, tail_budget_tokens=200, calibration=1.4)
        assert isinstance(idx, int)


def test_pick_split_point_returns_physical_index_not_view_index() -> None:
    """split_idx 是物理索引, 不是 view 索引。

    构造 view 总量 > budget 让算法走到 candidate-window 阶段, 验证返回的
    split_idx 是物理 transcript 索引(跳过老锚点 + prelude), 而不是 view 索引。
    """
    old_user = UserText(content="o" * 200_000)        # 50K tokens
    old_summary = AssistantText(
        content="老摘要" * 100, metadata={"is_summary": True}
    )
    # turn1 是 new 区域的"老 turn", 把它放大让 view 总量 > budget
    # turn1_user 20K chars → ~5K tokens; turn1 整体 ~5K tokens
    turn1_user = UserText(content="t1" * 20_000)       # 40_000 chars ~10K tokens
    turn1 = [
        turn1_user, StepStart(),
        AssistantText(content="r1"),
        TurnEnd(reason="normal"),
    ]
    turn2 = _turn(2_000, 2_000)                        # ~1K tokens
    turn3 = _turn(2_000, 2_000)                        # ~1K tokens
    anchor = Compaction(tail_start_id=turn1_user.id, trigger="auto")
    transcript = [old_user, old_summary, anchor] + turn1 + turn2 + turn3
    # view = [old_summary, turn1..., turn2..., turn3...] 总 ~12K tokens > 8K budget
    # → 不走 view-fits 短路
    # candidates = 末 2 turn = [turn2, turn3], 总 ~2K tokens ≤ 8K → 整两个 turn 进 tail

    split = pick_split_point(
        transcript,
        tail_budget_tokens=8_000,
        tail_candidate_turns=2,
    )
    # tail = [turn2, turn3]
    # 物理 split = 老锚点头 (3) + turn1 长度 (4)
    expected_split = 3 + len(turn1)  # 跳过老锚点 + turn1
    assert split == expected_split
    # 验证 tail 第一个 part 是 turn2[0] (UserText)
    assert transcript[split] is turn2[0]


class TestToolsSchemaPassthrough:
    def test_should_compact_passes_tools_schema_to_estimate(self) -> None:
        """should_compact 应把 tools_schema_text 透传给 estimate_tokens
        (降级路径)。传非空后估算应变大,可能翻越阈值。"""
        from agent_lg.compaction.policy import should_compact
        from agent_lg.transcript.parts import UserText

        transcript = [UserText(content="hi")]
        # 不传 tools_schema_text: 估算很小,不触发
        assert should_compact(
            last_input_tokens=0,
            transcript=transcript,
            threshold_tokens=100,
            calibration=1.0,
        ) is False
        # 传一段 ~500 token 的假 tool schema JSON: 触发压缩
        big_schema = json.dumps([{"name": f"tool_{i}", "description": "x" * 200} for i in range(10)])
        assert should_compact(
            last_input_tokens=0,
            transcript=transcript,
            threshold_tokens=100,
            calibration=1.0,
            tools_schema_text=big_schema,
        ) is True

    def test_pick_split_point_accepts_tools_schema_text(self) -> None:
        """pick_split_point 应接受 tools_schema_text 参数不抛。"""
        from agent_lg.compaction.policy import pick_split_point
        from agent_lg.transcript.parts import UserText

        transcript = [UserText(content="hello")]
        idx = pick_split_point(
            transcript,
            tail_budget_tokens=10_000,
            calibration=1.0,
            tools_schema_text='[{"name":"x"}]',
        )
        assert idx == 0  # view 塞得下,head_empty 早退

    def test_should_compact_passes_system_prompt_to_estimate(self) -> None:
        """should_compact 应把 system_prompt_text 透传给 estimate_tokens。"""
        from agent_lg.compaction.policy import should_compact
        from agent_lg.transcript.parts import UserText

        transcript = [UserText(content="hi")]
        big_sys = "You are a helpful assistant. " * 100  # ~500 tokens

        assert should_compact(
            last_input_tokens=0,
            transcript=transcript,
            threshold_tokens=100,
            calibration=1.0,
        ) is False

        assert should_compact(
            last_input_tokens=0,
            transcript=transcript,
            threshold_tokens=100,
            calibration=1.0,
            system_prompt_text=big_sys,
        ) is True

    def test_pick_split_point_does_not_pass_tools_schema_to_internal_estimate(
        self,
    ) -> None:
        """pick_split_point / _step_split_into_tail 内部 estimate **不** 应把
        tools_schema_text 加进 per-step / per-turn 估算(2026-07-07 修复)。

        `tail_budget_tokens` 语义 = "conversation 内容额度", caller 已把 tools_schema
        overhead 从 context_window 里扣掉。若内部估算再加 tools_schema, 会重复计入
        → tail_budget 较小时任何 step 都秒穿 budget → 永远 tail_too_large noop。

        回归护栏:构造一个明显能塞下的 tail (纯 conversation ~几百 tokens) + 特大
        tools_schema (~2000+ tokens) + 小 tail_budget=1200; 修复后应正常切出 tail
        (返回非 len(transcript))。修复前会因为 tools_schema 挤爆 budget 而
        tail_too_large。
        """
        from agent_lg.compaction.policy import pick_split_point

        # 构造 3 turn, 每 turn ~200 tokens conversation
        t1 = _turn(200, 200)   # ~100 tokens
        t2 = _turn(200, 200)   # ~100 tokens
        t3 = _turn(200, 200)   # ~100 tokens
        transcript = t1 + t2 + t3

        big_tools_schema = json.dumps(
            [
                {"name": f"tool_{i}", "description": "x" * 400}
                for i in range(10)
            ]
        )  # ~2000 tokens

        # tail_budget=1200 > 每 turn 内容量, view 总 ~300 tokens < 1200
        # → 期待 head_empty 早退 (split=0)
        split_no_schema = pick_split_point(
            transcript,
            tail_budget_tokens=1200,
            tail_candidate_turns=2,
        )
        split_with_schema = pick_split_point(
            transcript,
            tail_budget_tokens=1200,
            tail_candidate_turns=2,
            tools_schema_text=big_tools_schema,
        )
        assert split_no_schema == 0, "sanity: 无 schema 时应 head_empty"
        # 关键断言: 传 tools_schema 不应改变切分决策
        assert split_with_schema == split_no_schema, (
            f"tools_schema_text 不应参与内部切分估算; 无 schema split={split_no_schema}, "
            f"传大 schema split={split_with_schema} — 说明 tools_schema 被重复计入"
        )

    def test_pick_split_point_step_split_ignores_tools_schema(self) -> None:
        """更严的守护: 强制走到 _step_split_into_tail 的 step 内切分路径,
        验证 per-step 估算不加 tools_schema。

        构造: view 总量 > budget (逼过 view-fits 早退) + 单 turn > budget
        (逼过整 turn 加法, 落入 step 下沉切分)。step 本身很小, 内部估算
        若加 tools_schema 会秒穿。
        """
        from agent_lg.compaction.policy import pick_split_point

        # 一个大 turn (10K tokens 内容) + 一个小 turn 但内部拆 step
        big_head = _turn(20_000, 20_000)  # ~10K tokens
        last_turn = [
            UserText(content="ask"),
            StepStart(),
            AssistantText(content="short step 1"),
            StepStart(),
            AssistantText(content="short step 2"),
            TurnEnd(reason="normal"),
        ]
        transcript = big_head + last_turn

        big_tools_schema = json.dumps(
            [{"name": f"t_{i}", "description": "x" * 400} for i in range(10)]
        )  # ~2000 tokens

        # tail_budget=100: view >> 100, last_turn 整体也 > 100 (但内部 step 各 ~几 tokens)
        # → 强制落到 _step_split_into_tail; step 内容极短, 无 schema 时能切出 tail
        split_no_schema = pick_split_point(
            transcript,
            tail_budget_tokens=100,
            tail_candidate_turns=1,
        )
        split_with_schema = pick_split_point(
            transcript,
            tail_budget_tokens=100,
            tail_candidate_turns=1,
            tools_schema_text=big_tools_schema,
        )
        # 关键: 无论传不传 schema, 决策应一致 (tools_schema 不影响 step 切分)
        assert split_with_schema == split_no_schema, (
            f"step 层切分不应受 tools_schema 影响; 无 schema={split_no_schema}, "
            f"有 schema={split_with_schema}"
        )
        # 且不该是 tail_too_large (len(transcript))
        assert split_no_schema != len(transcript), (
            "sanity: 无 schema 且 step 极短时应能切出 tail, 不该 tail_too_large"
        )
