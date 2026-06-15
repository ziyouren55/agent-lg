"""model_specs registry 单元测试。"""
from __future__ import annotations

from agent_lg.llm.model_specs import ModelSpec, get_model_spec


def test_exact_match_gpt_4o_mini() -> None:
    spec = get_model_spec("gpt-4o-mini")
    assert spec is not None
    assert spec.context_window == 128_000


def test_prefix_match_dated_openai_id() -> None:
    spec = get_model_spec("gpt-4o-mini-2024-07-18")
    assert spec is not None
    assert spec.context_window == 128_000


def test_prefix_match_dated_anthropic_id() -> None:
    spec = get_model_spec("claude-3-5-sonnet-20241022")
    assert spec is not None
    assert spec.context_window == 200_000


def test_claude_4_does_not_collide_with_3_5() -> None:
    spec = get_model_spec("claude-sonnet-4-20250514")
    assert spec is not None
    assert spec.context_window == 200_000


def test_unknown_model_returns_none() -> None:
    assert get_model_spec("totally-unknown-xyz") is None


def test_longest_prefix_wins() -> None:
    # gpt-4o-mini-2024-07-18 同时命中 "gpt-4o-mini" 和 "gpt-4o" 两个候选,
    # 应取较长的 "gpt-4o-mini"
    spec = get_model_spec("gpt-4o-mini-2024-07-18")
    assert spec is not None
    assert spec.model_id == "gpt-4o-mini"


def test_gpt_41_distinguished_from_gpt_4() -> None:
    # gpt-4.1 和 gpt-4 都注册时, gpt-4.1-mini-x 应命中 gpt-4.1-mini (最长)
    spec = get_model_spec("gpt-4.1-mini-2025-04-14")
    assert spec is not None
    assert spec.context_window == 1_000_000


def test_returns_dataclass_with_model_id_and_context_window() -> None:
    spec = get_model_spec("gpt-4o-mini")
    assert isinstance(spec, ModelSpec)
    assert spec.model_id == "gpt-4o-mini"
    assert isinstance(spec.context_window, int)
