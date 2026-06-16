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
        # langchain-openai 只在 base_url/http_client 全空时自动开 stream_usage;
        # 我们 LiteLLM 网关一定带 base_url,http_capture 还会塞 http_async_client,
        # 必显式开,否则流式响应不带 include_usage,usage_metadata 永远空,
        # 触发判定的 last_input_tokens 拿不到真值,只能退回 chars/4 fallback。
        # ChatAnthropic 同名参数默认就是 True,显式传 True 也兼容。
        "stream_usage": True,
    }
    # base_url 参数名按底层 chat 类区分:
    # - ChatOpenAI: base_url=
    # - ChatAnthropic: anthropic_api_url=
    if cfg.llm_base_url:
        if meta.client_protocol == "anthropic":
            kwargs["anthropic_api_url"] = cfg.llm_base_url
        else:
            kwargs["base_url"] = cfg.llm_base_url
    # HTTP capture 仅对 ChatOpenAI 路径生效——它接受 http_async_client kwarg。
    # ChatAnthropic 内部 hardcode 构造 httpx,没有注入点;若需抓包改走代理或日志层。
    if cfg.llm_http_capture_enabled and meta.client_protocol != "anthropic":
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
