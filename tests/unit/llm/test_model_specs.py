"""model_specs registry 单元测试。"""
from __future__ import annotations

import re

import pytest

from agent_lg.llm.model_specs import ModelSpec, get_model_spec


# ---------- 既有: 基础前缀 / 日期版本号匹配 ----------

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
    """gpt-4o-mini-2024-07-18 应命中 gpt-4o-mini 而非 gpt-4o。"""
    spec = get_model_spec("gpt-4o-mini-2024-07-18")
    assert spec is not None
    assert spec.model_id == "gpt-4o-mini"


def test_gpt_41_distinguished_from_gpt_4() -> None:
    spec = get_model_spec("gpt-4.1-mini-2025-04-14")
    assert spec is not None
    assert spec.context_window == 1_047_576


def test_returns_dataclass_with_model_id_and_context_window() -> None:
    spec = get_model_spec("gpt-4o-mini")
    assert isinstance(spec, ModelSpec)
    assert spec.model_id == "gpt-4o-mini"
    assert isinstance(spec.context_window, int)


# ---------- 新增: Claude 4.x minor 版本号 ----------

def test_claude_opus_4_5_matches() -> None:
    """claude-opus-4.5 应命中 claude-opus-4 系列正则 (minor 版本号可选)。"""
    spec = get_model_spec("claude-opus-4.5")
    assert spec is not None
    assert spec.context_window == 200_000


def test_claude_opus_4_8_matches() -> None:
    spec = get_model_spec("claude-opus-4.8")
    assert spec is not None
    assert spec.context_window == 1_000_000


def test_claude_sonnet_4_6_matches() -> None:
    spec = get_model_spec("claude-sonnet-4.6")
    assert spec is not None
    assert spec.context_window == 1_000_000


def test_claude_haiku_4_5_matches() -> None:
    spec = get_model_spec("claude-haiku-4.5")
    assert spec is not None
    assert spec.context_window == 200_000


def test_claude_opus_4_with_date_suffix() -> None:
    """claude-opus-4-20250101 / claude-opus-4.5-20260101 都应命中。"""
    spec = get_model_spec("claude-opus-4-20250101")
    assert spec is not None
    assert spec.context_window == 200_000

    spec = get_model_spec("claude-opus-4.5-20260101")
    assert spec is not None
    assert spec.context_window == 200_000


# ---------- 新增: LiteLLM 网关命名 (anthropic--claude-X) ----------

def test_litellm_anthropic_prefix_strips() -> None:
    """anthropic--claude-sonnet-4 应命中 claude-sonnet-4 系列。"""
    spec = get_model_spec("anthropic--claude-sonnet-4")
    assert spec is not None
    assert spec.context_window == 200_000


def test_litellm_openai_prefix_strips() -> None:
    spec = get_model_spec("openai--gpt-4o-mini")
    assert spec is not None
    assert spec.context_window == 128_000


def test_litellm_reversed_naming_anthropic_claude_4_6_sonnet() -> None:
    """anthropic--claude-4.6-sonnet (LiteLLM 反转顺序: <minor>-<size>) 应命中。"""
    spec = get_model_spec("anthropic--claude-4.6-sonnet")
    assert spec is not None
    assert spec.context_window == 1_000_000


def test_litellm_reversed_naming_claude_4_opus() -> None:
    spec = get_model_spec("claude-4-opus")
    assert spec is not None
    assert spec.context_window == 200_000


def test_litellm_reversed_naming_with_prefix_claude_4_8_haiku() -> None:
    spec = get_model_spec("anthropic--claude-4.8-haiku")
    assert spec is not None
    assert spec.context_window == 200_000


# ---------- 新增: 不该匹配的反例 ----------

def test_random_string_does_not_match_any_pattern() -> None:
    assert get_model_spec("foo-bar-baz") is None


def test_partial_claude_does_not_match() -> None:
    """裸 'claude' 不带版本号不应命中任何 pattern。"""
    assert get_model_spec("claude") is None


def test_claude_3_does_not_match_4_pattern() -> None:
    """claude-opus-3 不该命中 claude-opus-4 pattern。"""
    assert get_model_spec("claude-opus-3") is None


# ---------- 新增: dataclass 字段 ----------

def test_model_spec_has_pattern_field() -> None:
    spec = get_model_spec("gpt-4o-mini")
    assert spec is not None
    assert isinstance(spec.pattern, re.Pattern)


# ---------- 新增: Task 4 - Claude 1M bug fix + 新模型补充 ----------


@pytest.mark.parametrize("model_id,expected", [
    # Claude 1M（现 bug：被当 200K）——反转命名 + 正向命名
    ("anthropic--claude-4.8-opus", 1_000_000),
    ("anthropic--claude-4.7-opus", 1_000_000),
    ("anthropic--claude-4.6-opus", 1_000_000),
    ("anthropic--claude-4.6-sonnet", 1_000_000),
    ("claude-opus-4.8", 1_000_000),
    ("claude-sonnet-4.6", 1_000_000),
    # Claude 200K（4.5 全系保持）
    ("anthropic--claude-4.5-opus", 200_000),
    ("anthropic--claude-4.5-sonnet", 200_000),
    ("anthropic--claude-4.5-haiku", 200_000),
    # GPT-5.x
    ("gpt-5.5", 1_050_000),
    ("gpt-5.4", 1_050_000),
    ("gpt-5", 400_000),
    ("gpt-5-mini", 400_000),
    # GPT-4.1 精确值
    ("gpt-4.1", 1_047_576),
    ("gpt-4.1-mini", 1_047_576),
    # Gemini
    ("gemini-2.5-pro", 1_048_576),
    ("gemini-2.5-flash", 1_048_576),
    ("gemini-2.5-flash-lite", 1_048_576),
    ("gemini-3.1-flash-lite", 1_048_576),
    ("gemini-3.5-flash", 1_048_576),
    # Perplexity
    ("sonar-pro", 200_000),
    ("sonar", 131_072),
])
def test_model_spec_context_windows(model_id: str, expected: int) -> None:
    spec = get_model_spec(model_id)
    assert spec is not None, f"{model_id} 未命中，会走 128K fallback"
    assert spec.context_window == expected
