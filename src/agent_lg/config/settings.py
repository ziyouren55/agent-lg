"""LLM 与运行配置加载。.env > 环境变量 > 默认值。"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from agent_lg.errors.types import ConfigError


class Settings(BaseSettings):
    """全局配置。alias 即 env 变量名（大小写不敏感）。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    llm_api_key: SecretStr = Field(..., alias="LLM_API_KEY")
    llm_base_url: str = Field(
        default="https://api.openai.com/v1", alias="LLM_BASE_URL"
    )
    llm_model_id: str = Field(default="gpt-4o-mini", alias="LLM_MODEL_ID")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """加载并缓存 Settings。env 缺失或非法时抛 ConfigError 而非 ValidationError。"""
    try:
        return Settings()  # type: ignore[call-arg]
    except ValidationError as exc:
        raise ConfigError(f"failed to load settings: {exc}") from exc
