"""route_compact 条件边：纯函数判定，不跑图。

签名变更后 (方向 3): trigger_chars → threshold_tokens; state 多读 last_input_tokens。
方向 4: 加 failure_streak_max 参数 + state.compact_failure_streak 熔断。
方向 5 (Task 4): 加 calibration 参数, estimate_tokens 路径。
"""
from __future__ import annotations

from agent_lg.graphs.react import _route_compact
from agent_lg.transcript import UserText


def _state(
    transcript: list,
    last_input_tokens: int = 0,
    compact_failure_streak: int = 0,
) -> dict:
    return {
        "transcript": transcript,
        "last_input_tokens": last_input_tokens,
        "compact_failure_streak": compact_failure_streak,
    }


def test_disabled_returns_call_llm() -> None:
    """compact_enabled=False 时无条件 call_llm,即便 token 已经超线。"""
    out = _route_compact(
        _state([UserText(content="x")], last_input_tokens=200_000),
        enabled=False,
        threshold_tokens=100_000,
        failure_streak_max=3,
        calibration=1.4,
        tools_schema_text=None,
        system_prompt_text=None,
    )
    assert out == "call_llm"


def test_routes_to_compact_when_tokens_exceed_threshold() -> None:
    out = _route_compact(
        _state([], last_input_tokens=110_000),
        enabled=True,
        threshold_tokens=108_000,
        failure_streak_max=3,
        calibration=1.4,
        tools_schema_text=None,
        system_prompt_text=None,
    )
    assert out == "compact"


def test_routes_to_call_llm_when_tokens_below_threshold() -> None:
    out = _route_compact(
        _state([UserText(content="short")], last_input_tokens=50_000),
        enabled=True,
        threshold_tokens=108_000,
        failure_streak_max=3,
        calibration=1.4,
        tools_schema_text=None,
        system_prompt_text=None,
    )
    assert out == "call_llm"


def test_falls_back_to_estimate_tokens_when_tokens_zero() -> None:
    """last_input_tokens=0 (首轮) → estimate_tokens 路径 (tiktoken + calibration)。

    chars=600 → tiktoken ~75 raw × 1.4 ≈ 105 tokens >= threshold=100 → compact。
    """
    out = _route_compact(
        _state([UserText(content="a" * 600)], last_input_tokens=0),
        enabled=True,
        threshold_tokens=100,
        failure_streak_max=3,
        calibration=1.4,
        tools_schema_text=None,
        system_prompt_text=None,
    )
    assert out == "compact"


def test_chars_fallback_below_threshold_returns_call_llm() -> None:
    out = _route_compact(
        _state([UserText(content="hi")], last_input_tokens=0),
        enabled=True,
        threshold_tokens=100,
        failure_streak_max=3,
        calibration=1.4,
        tools_schema_text=None,
        system_prompt_text=None,
    )
    assert out == "call_llm"


def test_state_without_last_input_tokens_key_uses_zero_default() -> None:
    """旧 archive replay / 不带字段的 state → .get(...,0) 兜底,走降级。"""
    state = {"transcript": [UserText(content="x")]}
    out = _route_compact(
        state,
        enabled=True,
        threshold_tokens=10_000,
        failure_streak_max=3,
        calibration=1.4,
        tools_schema_text=None,
        system_prompt_text=None,
    )
    assert out == "call_llm"


def test_route_compact_breaker_tripped_skips_compact() -> None:
    """streak >= max → 即使 tokens 超阈值也走 call_llm。"""
    state = _state([], last_input_tokens=200_000, compact_failure_streak=3)
    out = _route_compact(
        state, enabled=True, threshold_tokens=100_000, failure_streak_max=3,
        calibration=1.4,
        tools_schema_text=None,
        system_prompt_text=None,
    )
    assert out == "call_llm"


def test_route_compact_streak_below_max_still_compacts() -> None:
    state = _state([], last_input_tokens=200_000, compact_failure_streak=2)
    out = _route_compact(
        state, enabled=True, threshold_tokens=100_000, failure_streak_max=3,
        calibration=1.4,
        tools_schema_text=None,
        system_prompt_text=None,
    )
    assert out == "compact"


def test_route_compact_streak_zero_compacts_when_over_threshold() -> None:
    """sanity: 默认 streak=0 不影响原有路由。"""
    state = _state([], last_input_tokens=200_000, compact_failure_streak=0)
    out = _route_compact(
        state, enabled=True, threshold_tokens=100_000, failure_streak_max=3,
        calibration=1.4,
        tools_schema_text=None,
        system_prompt_text=None,
    )
    assert out == "compact"
