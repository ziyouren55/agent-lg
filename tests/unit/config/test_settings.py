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
    assert s.prune_tool_output_max_chars == 2000
    assert s.prune_protected_tools == ["task_write"]


def test_settings_recursion_limit_overridable_via_env(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_anthropic_direct(monkeypatch)
    monkeypatch.setenv("REACT_SOFT_LIMIT", "200")
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.react_soft_limit == 200


def test_compact_defaults(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_anthropic_direct(monkeypatch)
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.compact_enabled is True
    assert s.compact_trigger_chars == 60_000
    assert s.compact_preserve_recent_chars == 32_000
    assert s.compact_summary_max_chars == 4_000


def test_compact_preserve_must_be_less_than_trigger(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_anthropic_direct(monkeypatch)
    with pytest.raises(ValidationError):
        Settings(  # type: ignore[call-arg]
            _env_file=None,
            compact_trigger_chars=10_000,
            compact_preserve_recent_chars=10_000,
        )


def test_compact_trigger_chars_overridable_via_env(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_anthropic_direct(monkeypatch)
    monkeypatch.setenv("COMPACT_TRIGGER_CHARS", "100000")
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.compact_trigger_chars == 100_000


def test_compact_enabled_overridable_via_env(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_anthropic_direct(monkeypatch)
    monkeypatch.setenv("COMPACT_ENABLED", "false")
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.compact_enabled is False


def test_compact_trigger_below_preserve_default_via_env_raises(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_anthropic_direct(monkeypatch)
    monkeypatch.setenv("COMPACT_TRIGGER_CHARS", "10000")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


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
