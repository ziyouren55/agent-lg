"""LLM provider 注册表。

每个 provider key 对应一组元数据：用哪个 ChatXxx 类、是否需要 BASE_URL、
DefaultLLMClient 内部协议适配走哪条。

加新 provider（如 deepseek）只需在此字典加一行 + 同步更新 settings 的
LLM_API_PROVIDER Literal。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ProviderMeta:
    chat_class_path: str
    needs_base_url: bool
    client_protocol: Literal["anthropic", "openai"] | None


PROVIDERS: dict[str, ProviderMeta] = {
    "anthropic": ProviderMeta(
        chat_class_path="langchain_anthropic.ChatAnthropic",
        needs_base_url=False,
        client_protocol="anthropic",
    ),
    "openai": ProviderMeta(
        chat_class_path="langchain_openai.ChatOpenAI",
        needs_base_url=False,
        client_protocol="openai",
    ),
    "litellm": ProviderMeta(
        chat_class_path="langchain_openai.ChatOpenAI",
        needs_base_url=True,
        client_protocol=None,
    ),
}
