"""tests for agent_lg.llm.providers"""

from __future__ import annotations

from typing import get_args

from agent_lg.llm.providers import PROVIDERS, ProviderMeta


def test_providers_registry_has_three_keys() -> None:
    assert set(PROVIDERS) == {"anthropic", "openai", "litellm"}


def test_provider_anthropic_meta() -> None:
    meta = PROVIDERS["anthropic"]
    assert isinstance(meta, ProviderMeta)
    assert meta.chat_class_path == "langchain_anthropic.ChatAnthropic"
    assert meta.needs_base_url is False
    assert meta.client_protocol == "anthropic"


def test_provider_litellm_client_protocol_is_none() -> None:
    """网关场景 client_protocol 必须为 None，由用户填 LLM_MODEL_PROVIDER 决定。"""
    meta = PROVIDERS["litellm"]
    assert meta.needs_base_url is True
    assert meta.client_protocol is None


def test_providers_keys_match_settings_literal() -> None:
    """注册表 key 集合必须等于 Settings.llm_api_provider Literal 取值集合，防漂移。"""
    from agent_lg.config.settings import Settings

    field = Settings.model_fields["llm_api_provider"]
    literal_args = set(get_args(field.annotation))
    assert literal_args == set(PROVIDERS), (
        f"PROVIDERS keys {set(PROVIDERS)} != Literal args {literal_args}; "
        "加新 provider 时两边都要改"
    )
