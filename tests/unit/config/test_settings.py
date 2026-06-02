"""tests for agent_lg.config.settings"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent_lg.config.settings import Settings, get_settings
from agent_lg.errors.types import ConfigError


def _make_settings(**env: str) -> Settings:
    """绕过 .env 文件加载，从 kwargs 直接构造 Settings。

    pydantic-settings 在显式传 kwargs 时会跳过 env_file 加载（kwargs 优先级最高）。
    用 _env_file=None 进一步保证不去读磁盘。
    """
    return Settings(_env_file=None, **env)  # type: ignore[call-arg]


def test_settings_loads_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("LLM_MODEL_ID", "test-model")

    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.llm_api_key.get_secret_value() == "sk-test"
    assert s.llm_base_url == "https://example.com/v1"
    assert s.llm_model_id == "test-model"
    assert s.llm_temperature == 0.2  # 默认值


def test_settings_missing_api_key_raises_config_error(
    clean_llm_env: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_settings() 必须把 ValidationError 转成 ConfigError 抛出。"""
    # 让 get_settings() 内部的 Settings() 不去读 .env 文件
    monkeypatch.setattr(
        "agent_lg.config.settings.Settings",
        lambda **kw: Settings(_env_file=None, **kw),  # type: ignore[call-arg]
    )

    with pytest.raises(ConfigError) as exc_info:
        get_settings()

    # 不要让 ValidationError 直接冒到调用方
    assert not isinstance(exc_info.value, ValidationError)
    assert "failed to load settings" in str(exc_info.value)


def test_settings_secret_str_not_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    """SecretStr 应避免 api key 出现在 repr/log/exception 里。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-very-secret-12345")
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert "sk-very-secret-12345" not in repr(s)
    assert "sk-very-secret-12345" not in str(s)


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    """同进程内 get_settings 应返回同一实例（lru_cache）。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setattr(
        "agent_lg.config.settings.Settings",
        lambda **kw: Settings(_env_file=None, **kw),  # type: ignore[call-arg]
    )

    a = get_settings()
    b = get_settings()
    assert a is b


def test_settings_defaults_include_prune_and_recursion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """新加的 4 个字段有合理默认值。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.react_recursion_limit == 100
    assert s.prune_keep_turns == 2
    assert s.prune_tool_output_max_chars == 2000
    assert s.prune_protected_tools == ["task_write"]


def test_settings_recursion_limit_overridable_via_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("REACT_RECURSION_LIMIT", "200")
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.react_recursion_limit == 200


def test_compact_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """4 个 compact_* 字段有合理默认值。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.compact_enabled is True
    assert s.compact_trigger_chars == 60_000
    assert s.compact_preserve_recent_chars == 32_000
    assert s.compact_summary_max_chars == 4_000


def test_compact_preserve_must_be_less_than_trigger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """preserve >= trigger 会让压缩反复触发，model_validator 必须阻止。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    with pytest.raises(ValidationError):
        Settings(  # type: ignore[call-arg]
            _env_file=None,
            compact_trigger_chars=10_000,
            compact_preserve_recent_chars=10_000,
        )


def test_compact_trigger_chars_overridable_via_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("COMPACT_TRIGGER_CHARS", "100000")
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.compact_trigger_chars == 100_000


def test_compact_enabled_overridable_via_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("COMPACT_ENABLED", "false")
    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.compact_enabled is False


def test_compact_trigger_below_preserve_default_via_env_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """只改 trigger 到低于 preserve 默认值（32k）也要触发 validator。

    这是 mode=after 相对 mode=before 的核心价值：任意组合都检查。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("COMPACT_TRIGGER_CHARS", "10000")  # 10k < preserve 默认 32k
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_llm_provider_default_is_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    """LLM_PROVIDER 未设置时默认为 anthropic。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.llm_provider == "anthropic"


def test_llm_provider_explicit_anthropic_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.llm_provider == "anthropic"


def test_llm_provider_unknown_value_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Literal["anthropic"] 卡死取值;别的值应当被 pydantic 拒绝。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]
