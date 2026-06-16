"""tests for agent_lg.llm.factory"""

from __future__ import annotations

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from agent_lg.config.settings import Settings
from agent_lg.llm.factory import create_chat_model, resolve_client_protocol


def _make_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "LLM_API_KEY": "sk-test",
        "LLM_API_PROVIDER": "litellm",
        "LLM_MODEL_PROVIDER": "anthropic",
        "LLM_BASE_URL": "https://example.com/v1",
        "LLM_MODEL_ID": "test-model",
        "LLM_TEMPERATURE": 0.5,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


def test_factory_litellm_returns_chatopenai() -> None:
    s = _make_settings()
    m = create_chat_model(settings=s)
    assert isinstance(m, ChatOpenAI)
    assert str(m.openai_api_base) == "https://example.com/v1"


def test_factory_anthropic_returns_chatanthropic() -> None:
    from langchain_anthropic import ChatAnthropic

    s = _make_settings(
        LLM_API_PROVIDER="anthropic",
        LLM_MODEL_PROVIDER="",
        LLM_BASE_URL="",
        LLM_MODEL_ID="claude-sonnet-4-6",
    )
    m = create_chat_model(settings=s)
    assert isinstance(m, ChatAnthropic)


def test_factory_openai_returns_chatopenai() -> None:
    s = _make_settings(
        LLM_API_PROVIDER="openai",
        LLM_MODEL_PROVIDER="",
        LLM_BASE_URL="",
        LLM_MODEL_ID="gpt-4o",
    )
    m = create_chat_model(settings=s)
    assert isinstance(m, ChatOpenAI)


def test_factory_anthropic_no_base_url_omitted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeChatAnthropic:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    import langchain_anthropic

    monkeypatch.setattr(langchain_anthropic, "ChatAnthropic", FakeChatAnthropic)

    s = _make_settings(
        LLM_API_PROVIDER="anthropic",
        LLM_MODEL_PROVIDER="",
        LLM_BASE_URL="",
    )
    create_chat_model(settings=s)
    assert "base_url" not in captured
    assert "anthropic_api_url" not in captured


def test_factory_anthropic_explicit_base_url_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeChatAnthropic:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    import langchain_anthropic

    monkeypatch.setattr(langchain_anthropic, "ChatAnthropic", FakeChatAnthropic)

    s = _make_settings(
        LLM_API_PROVIDER="anthropic",
        LLM_MODEL_PROVIDER="",
        LLM_BASE_URL="https://my-proxy.example.com/anthropic",
    )
    create_chat_model(settings=s)
    assert captured.get("anthropic_api_url") == "https://my-proxy.example.com/anthropic"
    assert "base_url" not in captured


def test_create_chat_model_overrides_take_precedence() -> None:
    s = _make_settings(LLM_TEMPERATURE=0.5)
    m = create_chat_model(settings=s, temperature=0.9)
    assert m.temperature == 0.9


def test_create_chat_model_returns_basechatmodel_subclass() -> None:
    s = _make_settings()
    m = create_chat_model(settings=s)
    assert isinstance(m, BaseChatModel)


def test_create_chat_model_default_loads_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """不传 settings 时应走 get_settings()。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-from-env")
    monkeypatch.setenv("LLM_API_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL_ID", "claude-sonnet-4-6")
    monkeypatch.setattr(
        "agent_lg.config.settings.Settings",
        lambda **kw: Settings(_env_file=None, **kw),  # type: ignore[call-arg]
    )

    from langchain_anthropic import ChatAnthropic

    m = create_chat_model()
    assert isinstance(m, ChatAnthropic)


def test_resolve_client_protocol_anthropic_uses_registry() -> None:
    s = _make_settings(
        LLM_API_PROVIDER="anthropic",
        LLM_MODEL_PROVIDER="",
        LLM_BASE_URL="",
    )
    assert resolve_client_protocol(s) == "anthropic"


def test_resolve_client_protocol_openai_uses_registry() -> None:
    s = _make_settings(
        LLM_API_PROVIDER="openai",
        LLM_MODEL_PROVIDER="",
        LLM_BASE_URL="",
    )
    assert resolve_client_protocol(s) == "openai"


def test_resolve_client_protocol_litellm_uses_user_field() -> None:
    s = _make_settings(
        LLM_API_PROVIDER="litellm",
        LLM_MODEL_PROVIDER="anthropic",
        LLM_BASE_URL="https://example.com/v1",
    )
    assert resolve_client_protocol(s) == "anthropic"


def test_factory_litellm_forces_stream_usage_true() -> None:
    """LiteLLM 网关 + http capture 会让 langchain-openai 不自动开 stream_usage。
    factory 必须显式传 True,否则 usage_metadata 永远为空,
    last_input_tokens 拿不到真值,compact 触发只能走 chars/4 fallback。
    """
    s = _make_settings()
    m = create_chat_model(settings=s)
    assert m.stream_usage is True


def test_factory_anthropic_forces_stream_usage_true() -> None:
    s = _make_settings(
        LLM_API_PROVIDER="anthropic",
        LLM_MODEL_PROVIDER="",
        LLM_BASE_URL="",
        LLM_MODEL_ID="claude-sonnet-4-6",
    )
    m = create_chat_model(settings=s)
    assert m.stream_usage is True


def test_factory_openai_forces_stream_usage_true() -> None:
    s = _make_settings(
        LLM_API_PROVIDER="openai",
        LLM_MODEL_PROVIDER="",
        LLM_BASE_URL="",
        LLM_MODEL_ID="gpt-4o",
    )
    m = create_chat_model(settings=s)
    assert m.stream_usage is True


def test_factory_overrides_can_disable_stream_usage() -> None:
    """user override 优先级最高,允许显式关闭(虽然不建议)。"""
    s = _make_settings()
    m = create_chat_model(settings=s, stream_usage=False)
    assert m.stream_usage is False
