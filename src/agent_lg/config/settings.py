"""LLM 与运行配置加载。.env > 环境变量 > 默认值。"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from agent_lg.errors.types import ConfigError


class Settings(BaseSettings):
    """全局配置。alias 即 env 变量名（大小写不敏感）。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    llm_api_key: SecretStr = Field(..., alias="LLM_API_KEY")
    llm_base_url: str = Field(
        default="https://api.openai.com/v1", alias="LLM_BASE_URL"
    )
    llm_model_id: str = Field(default="gpt-4o-mini", alias="LLM_MODEL_ID")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")

    react_recursion_limit: int = Field(default=100, alias="REACT_RECURSION_LIMIT")
    prune_keep_turns: int = Field(default=2, alias="PRUNE_KEEP_TURNS")
    prune_tool_output_max_chars: int = Field(
        default=2000, alias="PRUNE_TOOL_OUTPUT_MAX_CHARS"
    )
    prune_protected_tools: list[str] = Field(
        default_factory=lambda: ["task_write"],
        alias="PRUNE_PROTECTED_TOOLS",
    )

    compact_enabled: bool = Field(default=True, alias="COMPACT_ENABLED")
    compact_trigger_chars: int = Field(default=60_000, alias="COMPACT_TRIGGER_CHARS")
    compact_preserve_recent_chars: int = Field(
        default=32_000, alias="COMPACT_PRESERVE_RECENT_CHARS"
    )
    compact_summary_max_chars: int = Field(
        default=4_000, alias="COMPACT_SUMMARY_MAX_CHARS"
    )

    @model_validator(mode="before")
    @classmethod
    def _check_compact_thresholds(cls, data: dict) -> dict:  # type: ignore[override]
        trigger_key = next(
            (k for k in ("compact_trigger_chars", "COMPACT_TRIGGER_CHARS") if k in data),
            None,
        )
        preserve_key = next(
            (k for k in ("compact_preserve_recent_chars", "COMPACT_PRESERVE_RECENT_CHARS") if k in data),
            None,
        )
        if trigger_key and preserve_key:
            try:
                trigger = int(data[trigger_key])
                preserve = int(data[preserve_key])
            except (TypeError, ValueError):
                return data
            if preserve >= trigger:
                raise ValueError(
                    "compact_preserve_recent_chars 必须严格小于 compact_trigger_chars，"
                    "否则压缩后仍超阈值会反复触发"
                )
        return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """加载并缓存 Settings。env 缺失或非法时抛 ConfigError 而非 ValidationError。"""
    try:
        return Settings()  # type: ignore[call-arg]
    except ValidationError as exc:
        raise ConfigError(f"failed to load settings: {exc}") from exc
