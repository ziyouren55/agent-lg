"""tests for agent_lg.config.settings"""

from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError

from agent_lg.config.settings import Settings, _emit_unknown_model_warning_once, get_settings
from agent_lg.errors.types import ConfigError


def _set_anthropic_direct(monkeypatch: pytest.MonkeyPatch) -> None:
    """统一给"不关心 provider 的测试"配一个最少必填组合：直连 anthropic。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")


def test_settings_loads_from_env(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_API_PROVIDER", "litellm")
    monkeypatch.setenv("LLM_MODEL_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("LLM_MODEL_ID", "test-model")

    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.llm_api_key.get_secret_value() == "sk-test"
    assert s.llm_base_url == "https://example.com/v1"
    assert s.llm_model_id == "test-model"
    assert s.llm_temperature == 0.2


def test_settings_missing_api_key_raises_config_error(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "agent_lg.config.settings.Settings",
        lambda **kw: Settings(_env_file=None, **kw),  # type: ignore[call-arg]
    )

    with pytest.raises(ConfigError) as exc_info:
        get_settings()

    assert not isinstance(exc_info.value, ValidationError)
    assert "failed to load settings" in str(exc_info.value)


def test_settings_secret_str_not_in_repr(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-very-secret-12345")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert "sk-very-secret-12345" not in repr(s)
    assert "sk-very-secret-12345" not in str(s)


def test_get_settings_is_cached(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    monkeypatch.setattr(
        "agent_lg.config.settings.Settings",
        lambda **kw: Settings(_env_file=None, **kw),  # type: ignore[call-arg]
    )

    a = get_settings()
    b = get_settings()
    assert a is b


def test_settings_defaults_include_prune_and_recursion(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_anthropic_direct(monkeypatch)
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.react_soft_limit == 50
    assert s.react_extension_grants == 3
    assert s.react_extension_size == 50
    assert s.react_hard_ceiling == 500
    assert s.prune_keep_turns == 2
    assert s.tool_output_max_chars_for_llm == 2000
    assert s.protected_tools_for_llm == ["task_write", "skill"]


def test_settings_recursion_limit_overridable_via_env(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_anthropic_direct(monkeypatch)
    monkeypatch.setenv("REACT_SOFT_LIMIT", "200")
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.react_soft_limit == 200


def test_compact_enabled_overridable_via_env(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_anthropic_direct(monkeypatch)
    monkeypatch.setenv("COMPACT_ENABLED", "false")
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.compact_enabled is False


def test_llm_api_provider_default_is_litellm(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_BASE_URL", "https://gateway.example.com/v1")
    monkeypatch.setenv("LLM_MODEL_PROVIDER", "anthropic")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.llm_api_provider == "litellm"


def test_llm_api_provider_anthropic_accepted(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.llm_api_provider == "anthropic"
    assert s.llm_model_provider == ""


def test_llm_api_provider_unknown_value_rejected(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_API_PROVIDER", "made-up")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_litellm_requires_base_url(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_API_PROVIDER", "litellm")
    monkeypatch.setenv("LLM_MODEL_PROVIDER", "anthropic")
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None)  # type: ignore[call-arg]
    assert "LLM_BASE_URL" in str(exc.value)


def test_litellm_requires_model_provider(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_API_PROVIDER", "litellm")
    monkeypatch.setenv("LLM_BASE_URL", "https://gateway.example.com/v1")
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None)  # type: ignore[call-arg]
    assert "LLM_MODEL_PROVIDER" in str(exc.value)


def test_anthropic_direct_model_provider_can_be_empty(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.llm_model_provider == ""


def test_anthropic_direct_model_provider_must_match_registry(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL_PROVIDER", "openai")
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None)  # type: ignore[call-arg]
    assert "anthropic" in str(exc.value)
    assert "openai" in str(exc.value)


# ---------------------------------------------------------------------------
# effective_context_window tests
# ---------------------------------------------------------------------------


def _make_settings(monkeypatch: pytest.MonkeyPatch, **overrides: str) -> Settings:
    """构造 Settings 实例（绕过 lru_cache 单例和 .env 文件, 用于参数化测试）。"""
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_API_PROVIDER", "openai")
    for k, v in overrides.items():
        monkeypatch.setenv(k, str(v))
    return Settings(_env_file=None)  # type: ignore[call-arg]


def test_effective_context_window_registry_hit(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _make_settings(monkeypatch, LLM_MODEL_ID="gpt-4o-mini")
    assert s.effective_context_window() == 128_000


def test_effective_context_window_anthropic_dated(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _make_settings(monkeypatch, LLM_MODEL_ID="claude-sonnet-4-20250514")
    assert s.effective_context_window() == 200_000


def test_effective_context_window_unknown_falls_back_to_128k(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _emit_unknown_model_warning_once.cache_clear()
    s = _make_settings(monkeypatch, LLM_MODEL_ID="totally-unknown-model-xyz")
    with caplog.at_level(logging.WARNING, logger="agent_lg.config.settings"):
        assert s.effective_context_window() == 128_000
    assert any(
        "totally-unknown-model-xyz" in rec.message for rec in caplog.records
    )


def test_effective_context_window_env_override_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    s = _make_settings(
        monkeypatch,
        LLM_MODEL_ID="gpt-4o-mini",
        MODEL_CONTEXT_WINDOW="500000",
    )
    assert s.effective_context_window() == 500_000


def test_effective_context_window_warning_emitted_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _emit_unknown_model_warning_once.cache_clear()
    s = _make_settings(monkeypatch, LLM_MODEL_ID="another-unknown-model")
    with caplog.at_level(logging.WARNING, logger="agent_lg.config.settings"):
        s.effective_context_window()
        s.effective_context_window()
        s.effective_context_window()
    matched = [
        rec for rec in caplog.records
        if "another-unknown-model" in rec.message
    ]
    assert len(matched) == 1


def test_model_context_window_must_be_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_API_PROVIDER", "openai")
    monkeypatch.setenv("MODEL_CONTEXT_WINDOW", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_compact_defaults_after_refactor(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """删 compact_trigger_chars 后,默认仍然 enabled,buffer=20K,preserve/summary 不变。"""
    _set_anthropic_direct(monkeypatch)
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.compact_enabled is True
    assert s.compact_buffer_tokens == 20_000
    assert s.compact_summary_max_chars == 4_000
    assert not hasattr(s, "compact_trigger_chars")  # 字段已删
    assert not hasattr(s, "compact_preserve_recent_chars")  # 方向 4 删除


def test_compact_buffer_tokens_overridable_via_env(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_anthropic_direct(monkeypatch)
    monkeypatch.setenv("COMPACT_BUFFER_TOKENS", "13000")
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.compact_buffer_tokens == 13_000


def test_compact_buffer_tokens_zero_allowed(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """允许 0 (退化为 effective_window 全用作触发线)。"""
    _set_anthropic_direct(monkeypatch)
    monkeypatch.setenv("COMPACT_BUFFER_TOKENS", "0")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.compact_buffer_tokens == 0


def test_compact_buffer_tokens_negative_rejected(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_anthropic_direct(monkeypatch)
    monkeypatch.setenv("COMPACT_BUFFER_TOKENS", "-1")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_compact_threshold_tokens_default(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """默认 model_id 命中 model_specs (gpt-4o-mini → 128K) → threshold = 108_000。"""
    _set_anthropic_direct(monkeypatch)
    monkeypatch.setenv("LLM_MODEL_ID", "gpt-4o-mini")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.compact_threshold_tokens() == 108_000


def test_compact_threshold_tokens_with_window_override(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_anthropic_direct(monkeypatch)
    monkeypatch.setenv("MODEL_CONTEXT_WINDOW", "200000")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.compact_threshold_tokens() == 180_000


def test_compact_threshold_tokens_negative_for_small_window(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """16K 窗口 - 20K buffer = -4_000 (合理,小窗口本应频繁触发)。"""
    _set_anthropic_direct(monkeypatch)
    monkeypatch.setenv("MODEL_CONTEXT_WINDOW", "16000")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.compact_threshold_tokens() == -4_000


# ---------------------------------------------------------------------------
# 方向 4 新增字段测试
# ---------------------------------------------------------------------------


def _make_settings_kw(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
    **overrides: object,
) -> Settings:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL_PROVIDER", "")
    monkeypatch.setenv("LLM_BASE_URL", "")
    monkeypatch.setenv("LLM_MODEL_ID", "claude-sonnet-4-6")
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


def test_tail_budget_tokens_default_is_none(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _make_settings_kw(clean_llm_env, monkeypatch)
    assert s.tail_budget_tokens is None


def test_tail_candidate_turns_default_2(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _make_settings_kw(clean_llm_env, monkeypatch)
    assert s.tail_candidate_turns == 2


def test_compact_failure_streak_max_default_3(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _make_settings_kw(clean_llm_env, monkeypatch)
    assert s.compact_failure_streak_max == 3


def test_effective_tail_budget_default_min_8k_quarter_ctx(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ctx=200_000 时 ctx//4=50_000 → min(8_000, 50_000)=8_000。"""
    s = _make_settings_kw(clean_llm_env, monkeypatch, model_context_window=200_000)
    assert s.effective_tail_budget() == 8_000


def test_effective_tail_budget_small_ctx_uses_quarter(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ctx=16_000 时 ctx//4=4_000 → min(8_000, 4_000)=4_000。"""
    s = _make_settings_kw(clean_llm_env, monkeypatch, model_context_window=16_000)
    assert s.effective_tail_budget() == 4_000


def test_effective_tail_budget_explicit_override(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _make_settings_kw(
        clean_llm_env,
        monkeypatch,
        model_context_window=200_000,
        tail_budget_tokens=12_000,
    )
    assert s.effective_tail_budget() == 12_000


def test_tail_candidate_turns_min_1(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ge=1 校验。"""
    with pytest.raises(ValidationError):
        _make_settings_kw(clean_llm_env, monkeypatch, tail_candidate_turns=0)


def test_compact_failure_streak_max_min_1(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValidationError):
        _make_settings_kw(clean_llm_env, monkeypatch, compact_failure_streak_max=0)


# ---------------------------------------------------------------------------
# Plan B Task 7: MCP 集成字段测试
# ---------------------------------------------------------------------------


def test_settings_mcp_enabled_default_true(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.mcp_enabled is True


def test_settings_mcp_timeout_default_60(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.mcp_timeout_default_sec == 60


def test_settings_mcp_debug_default_false(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.mcp_debug is False


def test_settings_mcp_env_overrides(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    monkeypatch.setenv("MCP_ENABLED", "false")
    monkeypatch.setenv("MCP_TIMEOUT_DEFAULT_SEC", "120")
    monkeypatch.setenv("MCP_DEBUG", "true")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.mcp_enabled is False
    assert s.mcp_timeout_default_sec == 120
    assert s.mcp_debug is True


def test_settings_mcp_timeout_rejects_zero_and_negative(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "test")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    monkeypatch.setenv("MCP_TIMEOUT_DEFAULT_SEC", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_mcp_connect_timeout_default(monkeypatch):
    """mcp_connect_timeout_sec 默认 15s，区别于工具调用超时 60s。"""
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    from agent_lg.config.settings import Settings
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.mcp_connect_timeout_sec == 15
    # 与工具调用超时是两个独立字段
    assert s.mcp_timeout_default_sec == 60


def test_mcp_connect_timeout_env_override(monkeypatch):
    """MCP_CONNECT_TIMEOUT_SEC 环境变量覆盖默认值。"""
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    monkeypatch.setenv("MCP_CONNECT_TIMEOUT_SEC", "3")
    from agent_lg.config.settings import Settings
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.mcp_connect_timeout_sec == 3


def test_mcp_connect_timeout_rejects_zero(monkeypatch):
    """gt=0 约束：0 或负数被 pydantic 拒。"""
    import pytest
    from pydantic import ValidationError
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    monkeypatch.setenv("MCP_CONNECT_TIMEOUT_SEC", "0")
    from agent_lg.config.settings import Settings
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]
