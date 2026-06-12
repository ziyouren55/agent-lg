"""LLM 与运行配置加载。.env > 环境变量 > 默认值。"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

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
    llm_base_url: str = Field(default="", alias="LLM_BASE_URL")
    llm_model_id: str = Field(default="gpt-4o-mini", alias="LLM_MODEL_ID")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")
    llm_api_provider: Literal["anthropic", "openai", "litellm"] = Field(
        default="litellm", alias="LLM_API_PROVIDER"
    )
    llm_model_provider: Literal["anthropic", "openai", ""] = Field(
        default="", alias="LLM_MODEL_PROVIDER"
    )

    react_soft_limit: int = Field(
        default=50, alias="REACT_SOFT_LIMIT",
        description="单次 invoke 的 recursion_limit, 撞顶后触发续杯判定",
    )
    react_extension_grants: int = Field(
        default=3, alias="REACT_EXTENSION_GRANTS",
        description="本轮最多续杯几次, 0=禁用续杯",
    )
    react_extension_size: int = Field(
        default=50, alias="REACT_EXTENSION_SIZE",
        description="每次续杯追加多少 step",
    )
    react_hard_ceiling: int = Field(
        default=500, alias="REACT_HARD_CEILING",
        description="本轮 step 总数硬上限, 兜底防跑飞",
    )
    prune_keep_turns: int = Field(default=2, alias="PRUNE_KEEP_TURNS")
    prune_tool_output_max_chars: int = Field(
        default=2000, alias="PRUNE_TOOL_OUTPUT_MAX_CHARS"
    )
    prune_protected_tools: list[str] = Field(
        default_factory=lambda: ["task_write"],
        alias="PRUNE_PROTECTED_TOOLS",
    )

    log_enabled: bool = Field(default=True, alias="LOG_ENABLED")
    log_dir: str = Field(default="logs", alias="LOG_DIR")
    log_max_files: int = Field(default=20, alias="LOG_MAX_FILES")

    compact_enabled: bool = Field(default=True, alias="COMPACT_ENABLED")
    compact_trigger_chars: int = Field(default=60_000, alias="COMPACT_TRIGGER_CHARS")
    compact_preserve_recent_chars: int = Field(
        default=32_000, alias="COMPACT_PRESERVE_RECENT_CHARS"
    )
    compact_summary_max_chars: int = Field(
        default=4_000, alias="COMPACT_SUMMARY_MAX_CHARS"
    )

    archive_enabled: bool = Field(default=True, alias="AGENT_LG_ARCHIVE_ENABLED")
    archive_dir: str = Field(default="", alias="AGENT_LG_ARCHIVE_DIR")

    tool_timeout_default_sec: float = Field(
        default=30.0, alias="TOOL_TIMEOUT_DEFAULT_SEC"
    )
    tool_timeout_max_sec: float = Field(
        default=300.0, alias="TOOL_TIMEOUT_MAX_SEC"
    )

    llm_http_capture_enabled: bool = Field(
        default=False, alias="LLM_HTTP_CAPTURE_ENABLED"
    )
    llm_http_capture_dir: str = Field(
        default="logs/http", alias="LLM_HTTP_CAPTURE_DIR"
    )

    @model_validator(mode="after")
    def _check_compact_thresholds(self) -> Settings:
        if self.compact_preserve_recent_chars >= self.compact_trigger_chars:
            raise ValueError(
                "compact_preserve_recent_chars 必须严格小于 compact_trigger_chars，"
                "否则压缩后仍超阈值会反复触发"
            )
        return self

    @model_validator(mode="after")
    def _check_api_provider_model_provider_consistency(self) -> Settings:
        from agent_lg.llm.providers import PROVIDERS

        meta = PROVIDERS[self.llm_api_provider]

        if meta.client_protocol is not None:
            if (
                self.llm_model_provider
                and self.llm_model_provider != meta.client_protocol
            ):
                raise ValueError(
                    f"LLM_API_PROVIDER={self.llm_api_provider} 是直连场景，"
                    f"LLM_MODEL_PROVIDER 必须留空或填 {meta.client_protocol!r}，"
                    f"实际填了 {self.llm_model_provider!r}"
                )
        else:
            if not self.llm_model_provider:
                raise ValueError(
                    f"LLM_API_PROVIDER={self.llm_api_provider} 是网关场景，"
                    f"必须填 LLM_MODEL_PROVIDER 告诉系统网关后接的真实模型厂商。"
                    f"TODO: 未来 TUI 阶段把这个字段做成下拉选项"
                )

        if meta.needs_base_url and not self.llm_base_url:
            raise ValueError(
                f"LLM_API_PROVIDER={self.llm_api_provider} 必须填 LLM_BASE_URL"
            )

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """加载并缓存 Settings。env 缺失或非法时抛 ConfigError 而非 ValidationError。"""
    try:
        return Settings()  # type: ignore[call-arg]
    except ValidationError as exc:
        raise ConfigError(f"failed to load settings: {exc}") from exc
