"""route_compact 条件边：纯函数判定，不跑图。

签名变更后 (方向 3): trigger_chars → threshold_tokens; state 多读 last_input_tokens。
"""
from __future__ import annotations

from agent_lg.graphs.react import _route_compact
from agent_lg.transcript import UserText


def _state(transcript: list, last_input_tokens: int = 0) -> dict:
    return {
        "transcript": transcript,
        "last_input_tokens": last_input_tokens,
    }


def test_disabled_returns_call_llm() -> None:
    """compact_enabled=False 时无条件 call_llm,即便 token 已经超线。"""
    out = _route_compact(
        _state([UserText(content="x")], last_input_tokens=200_000),
        enabled=False,
        threshold_tokens=100_000,
    )
    assert out == "call_llm"


def test_routes_to_compact_when_tokens_exceed_threshold() -> None:
    out = _route_compact(
        _state([], last_input_tokens=110_000),
        enabled=True,
        threshold_tokens=108_000,
    )
    assert out == "compact"


def test_routes_to_call_llm_when_tokens_below_threshold() -> None:
    out = _route_compact(
        _state([UserText(content="short")], last_input_tokens=50_000),
        enabled=True,
        threshold_tokens=108_000,
    )
    assert out == "call_llm"


def test_falls_back_to_chars_when_tokens_zero() -> None:
    """last_input_tokens=0 (首轮) → chars/4 降级。

    chars=440 → //4=110 >= threshold=100 → compact。
    """
    out = _route_compact(
        _state([UserText(content="a" * 440)], last_input_tokens=0),
        enabled=True,
        threshold_tokens=100,
    )
    assert out == "compact"


def test_chars_fallback_below_threshold_returns_call_llm() -> None:
    out = _route_compact(
        _state([UserText(content="hi")], last_input_tokens=0),
        enabled=True,
        threshold_tokens=100,
    )
    assert out == "call_llm"


def test_state_without_last_input_tokens_key_uses_zero_default() -> None:
    """旧 archive replay / 不带字段的 state → .get(...,0) 兜底,走降级。"""
    state = {"transcript": [UserText(content="x")]}
    out = _route_compact(state, enabled=True, threshold_tokens=10_000)
    assert out == "call_llm"
