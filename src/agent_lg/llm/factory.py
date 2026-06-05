"""LLM 工厂。整个项目唯一允许 import 具体 ChatXxx 类的地方。"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel

from agent_lg.config.settings import Settings, get_settings
from agent_lg.llm.providers import PROVIDERS
from agent_lg.llm.transport import make_http_client


def create_chat_model(
    settings: Settings | None = None,
    **overrides: Any,
) -> BaseChatModel:
    """按 cfg.llm_api_provider 查注册表，分发底层 chat model 类。

    base_url 处理：留空时不传给底层 ChatXxx，让其各自走默认 endpoint
    （ChatOpenAI → api.openai.com，ChatAnthropic → api.anthropic.com）；
    填了则无条件信任传给底层。

    llm_http_capture_enabled=True 时构造一个挂了 request hook 的 httpx
    AsyncClient 注入进去，把真实 wire payload 落到 llm_http_capture_dir。
    """
    cfg = settings or get_settings()
    meta = PROVIDERS[cfg.llm_api_provider]

    module_path, class_name = meta.chat_class_path.rsplit(".", 1)
    chat_class = getattr(import_module(module_path), class_name)

    kwargs: dict[str, Any] = {
        "api_key": cfg.llm_api_key.get_secret_value(),
        "model": cfg.llm_model_id,
        "temperature": cfg.llm_temperature,
    }
    if cfg.llm_base_url:
        kwargs["base_url"] = cfg.llm_base_url
    if cfg.llm_http_capture_enabled:
        kwargs["http_async_client"] = make_http_client(
            capture_dir=Path(cfg.llm_http_capture_dir)
        )
    kwargs.update(overrides)
    return chat_class(**kwargs)


def resolve_client_protocol(settings: Settings | None = None) -> str:
    """据 api_provider 注册表 + 用户填的 model_provider，推导 DefaultLLMClient 协议。"""
    cfg = settings or get_settings()
    meta = PROVIDERS[cfg.llm_api_provider]
    return meta.client_protocol or cfg.llm_model_provider
