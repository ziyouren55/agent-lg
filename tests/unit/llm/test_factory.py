"""tests for agent_lg.llm.factory"""

from __future__ import annotations

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from agent_lg.config.settings import Settings
from agent_lg.llm.factory import create_chat_model


def _make_settings(**overrides: object) -> Settings:
    """构造一个完整的 Settings，跳过 .env 加载。"""
    base: dict[str, object] = {
        "LLM_API_KEY": "sk-test",
        "LLM_BASE_URL": "https://example.com/v1",
        "LLM_MODEL_ID": "test-model",
        "LLM_TEMPERATURE": 0.5,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)  # type: ignore[call-arg]


def test_create_chat_model_returns_basechatmodel_subclass() -> None:
    s = _make_settings()
    m = create_chat_model(settings=s)
    assert isinstance(m, BaseChatModel)


def test_create_chat_model_uses_settings_values() -> None:
    s = _make_settings(LLM_MODEL_ID="custom-model", LLM_TEMPERATURE=0.7)
    m = create_chat_model(settings=s)
    # 实际类型是 ChatOpenAI；测试可以下钻确认配置生效
    assert isinstance(m, ChatOpenAI)
    assert m.model_name == "custom-model"
    assert m.temperature == 0.7
    # base_url 字段名在 ChatOpenAI 上是 openai_api_base
    assert str(m.openai_api_base) == "https://example.com/v1"


def test_create_chat_model_overrides_take_precedence() -> None:
    s = _make_settings(LLM_TEMPERATURE=0.5)
    m = create_chat_model(settings=s, temperature=0.9)
    assert isinstance(m, ChatOpenAI)
    assert m.temperature == 0.9


def test_create_chat_model_default_loads_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """不传 settings 时应走 get_settings()。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-from-env")
    monkeypatch.setenv("LLM_MODEL_ID", "env-model")
    monkeypatch.setattr(
        "agent_lg.config.settings.Settings",
        lambda **kw: Settings(_env_file=None, **kw),  # type: ignore[call-arg]
    )

    m = create_chat_model()
    assert isinstance(m, ChatOpenAI)
    assert m.model_name == "env-model"
