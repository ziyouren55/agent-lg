"""LLM 工厂。整个项目唯一允许 import ChatOpenAI 的地方。"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from agent_lg.config.settings import Settings, get_settings


def create_chat_model(
    settings: Settings | None = None,
    **overrides: Any,
) -> BaseChatModel:
    """创建 OpenAI 兼容的 chat model。

    业务代码用 BaseChatModel 类型注解持有返回值，不要写 ChatOpenAI——
    这样将来换底层实现时只改本文件即可。

    Args:
        settings: 显式注入的配置；None 时调 get_settings()。
        **overrides: 透传到 ChatOpenAI 的字段（model / temperature / timeout 等）。
            主要给测试或临时调参用。
    """
    cfg = settings or get_settings()
    kwargs: dict[str, Any] = {
        "api_key": cfg.llm_api_key.get_secret_value(),
        "base_url": cfg.llm_base_url,
        "model": cfg.llm_model_id,
        "temperature": cfg.llm_temperature,
    }
    kwargs.update(overrides)
    return ChatOpenAI(**kwargs)
