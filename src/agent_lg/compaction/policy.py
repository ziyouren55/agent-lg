"""compact 触发与切点选择。纯函数，不做 I/O。"""
from __future__ import annotations

from agent_lg.compaction.estimate import estimate_tokens
from agent_lg.transcript.parts import (
    Part,
    StepStart,
    TurnEnd,
    UserText,
)
from agent_lg.transcript.transcript import Transcript


def should_compact(
    *,
    last_input_tokens: int,
    transcript: list[Part],
    threshold_tokens: int,
    calibration: float = 1.0,
    tools_schema_text: str | None = None,
    system_prompt_text: str | None = None,
) -> bool:
    """触发判定。

    优先用真实 input_tokens(来自上一次 LLM call 的 usage_metadata)。
    缺失时(首轮 LLM call 前 / provider 不返 usage / 异常)用 estimate_tokens 估算降级,
    此时 tools_schema_text 与 system_prompt_text 参与估算,与 LLM 真实 input_tokens 口径贴近。

    threshold_tokens 由调用方从 settings.compact_threshold_tokens() 注入;
    policy 层不读 settings,保持函数纯。

    边界:last_input_tokens >= threshold_tokens 即触发(包含相等,与方向 4
    `tail_budget_tokens` 的 `>=` 边界保持一致)。
    """
    if last_input_tokens > 0:
        return last_input_tokens >= threshold_tokens
    return estimate_tokens(
        transcript,
        calibration=calibration,
        tools_schema_text=tools_schema_text,
        system_prompt_text=system_prompt_text,
    ).tokens >= threshold_tokens


def pick_split_point(
    transcript: list[Part],
    *,
    tail_budget_tokens: int,
    tail_candidate_turns: int = 2,
    calibration: float = 1.0,
    tools_schema_text: str | None = None,
    system_prompt_text: str | None = None,
) -> int:
    """从右往左按 turn 边界倒序累加,撞 budget 时下沉到 turn 内 step 切。

    返回 split_idx (物理 transcript 索引):
      - 0          → view 整张在 budget 内 (生产不可达; runner 走 head_empty)
      - len(parts) → 末 turn 第 1 个 step 都撑不下 (runner 走 tail_too_large)
      - 其他       → 物理 head = transcript[:split_idx], tail = transcript[split_idx:]

    **tools_schema_text / system_prompt_text 语义说明**: 两个参数都接受但
    **内部 estimate 调用不透传**。理由: `tail_budget_tokens` 语义 =
    "conversation 内容额度"(caller 通过 `settings.effective_tail_budget()`
    已经把 system prompt / tools schema 等每轮固定 overhead 从 context_window
    里扣掉了),per-step / per-turn 估算如果再加固定 overhead 会重复计入,
    导致每步都秒穿 budget → 全部 tail_too_large 早退 (2026-07-07 修复:
    tools_schema_text 之前一直透传是 Task 1 遗留,tail_budget 小时挤爆
    每个 step)。参数保留是为了 API 对称 / 未来引入 wire_overhead 显式建模
    时统一透传口径。

    should_compact / estimate_tokens 面向 LLM 定义域,需要加 tools_schema
    (那是 LLM 真实吃的 tokens);本函数面向 conversation 切分决策,不需要。

    算法:
    1. filter_compacted 得 view (剥离老 summary 之前的所有 + 老锚点 prelude)
    2. view 为空 → return len(transcript) (degenerate noop)
    3. view 总 tokens ≤ budget → return 0
    4. 划 turn (view 上, UserText 起 / TurnEnd 收;末尾若没 TurnEnd 则合并末候选)
    5. 倒序加最末 N 个候选 turn:
        - 整 turn 塞得下 → 加;塞不下 → 下沉到该 turn 内 step 切
    6. step 内倒序加,塞不下停;一个都没加进 → return len(transcript)
    7. 映射 tail[0].id → 物理索引,return 之
    """
    if not transcript:
        return 0

    view = Transcript.from_parts(transcript).filter_compacted().parts
    if not view:
        return len(transcript)
    # 内部 per-view / per-turn / per-step 估算与 tail_budget 同口径
    # (conversation 内容额度), tools_schema_text / system_prompt_text 均不透传。
    if estimate_tokens(
        view,
        calibration=calibration,
    ).tokens <= tail_budget_tokens:
        return 0

    turns = _split_into_turns(view)
    if not turns:
        return len(transcript)

    candidates = turns[-tail_candidate_turns:]
    tail_view: list[Part] = []
    total = 0

    # 倒序加 turn (粗粒度)
    overflow_turn: list[Part] | None = None
    for turn in reversed(candidates):
        turn_tokens = estimate_tokens(
            turn,
            calibration=calibration,
        ).tokens
        if total + turn_tokens > tail_budget_tokens:
            overflow_turn = turn
            break
        total += turn_tokens
        tail_view = list(turn) + tail_view

    # 撞 budget → 在 overflow_turn 内 step 切 (细粒度)
    if overflow_turn is not None:
        added = _step_split_into_tail(
            overflow_turn, total, tail_budget_tokens, tail_view,
            calibration,
        )
        if added == 0 and not tail_view:
            # 一个 step 都加不进, 又没有完整 turn → tail_too_large
            return len(transcript)

    if not tail_view:
        # 极端: 所有候选 turn 都撑不下且无下沉成功
        return len(transcript)

    # 映射 tail_view[0].id → 物理索引
    first_id = tail_view[0].id
    for i, part in enumerate(transcript):
        if part.id == first_id:
            return i
    raise RuntimeError(
        f"pick_split_point: tail head id {first_id!r} not in physical transcript"
    )


def _split_into_turns(view: list[Part]) -> list[list[Part]]:
    """按 UserText 起 / TurnEnd 收切 turn。

    末尾若没 TurnEnd (tools 出口触发场景),把"半 turn"和倒数第 1 个完整 turn
    合并视为最末候选;若只有半 turn (前面没完整 turn) 则单独算一个 turn。
    """
    turns: list[list[Part]] = []
    current: list[Part] = []
    for part in view:
        if isinstance(part, UserText):
            if current:
                turns.append(current)
            current = [part]
        else:
            current.append(part)
            if isinstance(part, TurnEnd):
                turns.append(current)
                current = []

    # 末尾遗留 (无 TurnEnd 的半 turn): 合并到上一个 turn
    if current:
        if turns:
            turns[-1].extend(current)
        else:
            turns.append(current)

    return turns


def _step_split_into_tail(
    turn: list[Part],
    total: int,
    budget: int,
    tail_view: list[Part],
    calibration: float = 1.0,
    tools_schema_text: str | None = None,
    system_prompt_text: str | None = None,
) -> int:
    """把 turn 拆成 step (StepStart 起, 下个 StepStart 或 turn 末 收),
    倒序加进 tail_view 直到撞 budget。返回实际加了多少 step。

    契约:tail_view 原地前置 prepend;total 入参仅本次决策用,不回写。
    返回 added(实际加进的 step 数)。

    tools_schema_text / system_prompt_text **参数保留但不透传** — 见
    pick_split_point docstring "tools_schema_text / system_prompt_text 语义说明"。
    """
    steps = _split_into_steps(turn)
    added = 0
    for step in reversed(steps):
        # 内部 per-step 估算与 tail_budget 同口径 (conversation 内容额度),
        # tools_schema / system_prompt 是每轮固定 overhead, 已在 budget 计算时扣除,
        # 此处不重复计入。
        step_tokens = estimate_tokens(
            step,
            calibration=calibration,
        ).tokens
        if total + step_tokens > budget:
            break
        total += step_tokens
        tail_view[:0] = step
        added += 1
    return added


def _split_into_steps(turn: list[Part]) -> list[list[Part]]:
    """把一个 turn 切成若干 step。

    step 起点 = StepStart;turn 内第 1 个 StepStart 之前的部分 (UserText) 单独算
    一个"前缀段",和第 1 个 step 合并 (因为压缩切点不能切在 UserText 之后、
    StepStart 之前的间隙——那样 tail 会缺 UserText 锚)。
    """
    steps: list[list[Part]] = []
    current: list[Part] = []
    for part in turn:
        if isinstance(part, StepStart):
            if current:
                steps.append(current)
            current = [part]
        else:
            current.append(part)
    if current:
        steps.append(current)

    # 若第 1 段不是以 StepStart 起 (说明前面有 UserText 等),把它和第 2 段合并
    if steps and not isinstance(steps[0][0], StepStart) and len(steps) >= 2:
        steps[1] = steps[0] + steps[1]
        steps.pop(0)
    return steps
