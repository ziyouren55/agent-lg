"""LLM 与运行配置加载。.env > 环境变量 > 默认值。"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, ValidationError, model_validator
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
    tool_output_max_chars_for_llm: int = Field(
        default=2000,
        validation_alias=AliasChoices(
            "TOOL_OUTPUT_MAX_CHARS_FOR_LLM",
            "PRUNE_TOOL_OUTPUT_MAX_CHARS",
        ),
    )
    protected_tools_for_llm: list[str] = Field(
        default_factory=lambda: ["task_write", "skill"],  # skill body 是指令,prune 不截断
        validation_alias=AliasChoices(
            "PROTECTED_TOOLS_FOR_LLM",
            "PRUNE_PROTECTED_TOOLS",
        ),
    )

    log_enabled: bool = Field(default=True, alias="LOG_ENABLED")
    log_dir: str = Field(default="logs", alias="LOG_DIR")
    log_max_files: int = Field(default=20, alias="LOG_MAX_FILES")

    compact_enabled: bool = Field(default=True, alias="COMPACT_ENABLED")
    permission_enabled: bool = Field(default=True, alias="PERMISSION_ENABLED")
    compact_buffer_tokens: int = Field(
        default=20_000, alias="COMPACT_BUFFER_TOKENS", ge=0,
        description=(
            "压缩触发线 = effective_context_window() - compact_buffer_tokens。"
            "对齐 OpenCode COMPACTION_BUFFER=20_000。允许 0,禁止负数。"
        ),
    )
    compact_summary_max_chars: int = Field(
        default=4_000, alias="COMPACT_SUMMARY_MAX_CHARS"
    )
    token_estimate_calibration: float = Field(
        default=1.0,
        alias="TOKEN_ESTIMATE_CALIBRATION",
        gt=0,
        description=(
            "tiktoken (cl100k_base) → 真实 LLM token 的校准系数。"
            "默认 1.0 是中性起点(2026-07-06 起补齐 tools schema 到估算里,"
            "原 1.4 隐含的补偿已解除)。纯英文 ≈ 1.0,纯中文 ≈ 1.4-1.8,"
            "CJK + 代码混合建议实测重校。调用方从此字段透传给 "
            "estimate_tokens(calibration=...)。"
        ),
    )
    debug_force_tokenizer_estimate: bool = Field(
        default=False,
        alias="DEBUG_FORCE_TOKENIZER_ESTIMATE",
        description=(
            "DEBUG: True 时 context_status() 跳过 LLM 真值路径,强制走 "
            "estimate_tokens(含 tools_schema_text) 验证估算精度。"
            "此模式下估算包含 tools schema,与 LLM 真实 input_tokens 口径贴近,"
            "剩余偏差主要来自 tiktoken (cl100k_base) 与目标 provider tokenizer 的差异。"
            "不影响 should_compact / pick_split_point,仅影响 toolbar 显示数据。"
        ),
    )
    # —— 方向 4 新增 ——
    tail_budget_tokens: int | None = Field(
        default=None, alias="TAIL_BUDGET_TOKENS",
        description=(
            "压缩后 tail 区段 tokens 的严格硬上限。"
            "未设则取 min(8_000, effective_context_window() // 4)。"
            "对齐 OpenCode MAX_PRESERVE_RECENT_TOKENS。"
        ),
    )
    tail_candidate_turns: int = Field(
        default=2, alias="TAIL_CANDIDATE_TURNS", ge=1,
        description=(
            "压缩后 tail 区段最多保留的 turn 数。"
            "对齐 OpenCode DEFAULT_TAIL_TURNS。"
        ),
    )
    compact_failure_streak_max: int = Field(
        default=3, alias="COMPACT_FAILURE_STREAK_MAX", ge=1,
        description=(
            "连续 N 次结构性压缩失败后熔断,自动压缩暂停。"
            "对齐 Claude Code MAX_CONSECUTIVE_AUTOCOMPACT_FAILURES。"
            "设极大值(99)等价关闭熔断,作回退手段。"
        ),
    )

    archive_enabled: bool = Field(default=True, alias="AGENT_LG_ARCHIVE_ENABLED")
    archive_dir: str = Field(default="", alias="AGENT_LG_ARCHIVE_DIR")

    memory_enabled: bool = Field(default=True, alias="AGENT_LG_MEMORY_ENABLED")
    memory_dir: str = Field(default="", alias="AGENT_LG_MEMORY_DIR")
    memory_recall_top_k: int = Field(default=5, alias="AGENT_LG_MEMORY_RECALL_TOP_K")
    memory_extract_enabled: bool = Field(default=True, alias="AGENT_LG_MEMORY_EXTRACT_ENABLED")
    memory_remember_tool_enabled: bool = Field(
        default=True, alias="AGENT_LG_MEMORY_REMEMBER_TOOL_ENABLED"
    )
    memory_freshness_warn_days: int = Field(default=7, alias="AGENT_LG_MEMORY_FRESHNESS_WARN_DAYS")

    tool_timeout_default_sec: float = Field(
        default=30.0, alias="TOOL_TIMEOUT_DEFAULT_SEC"
    )
    tool_timeout_max_sec: float = Field(
        default=300.0, alias="TOOL_TIMEOUT_MAX_SEC"
    )

    # MCP 集成配置(Plan B)
    mcp_enabled: bool = Field(
        default=True, alias="MCP_ENABLED",
        description=(
            "是否启用 MCP 子系统。False = --no-mcp 等效(启动时不建 McpManager,"
            "tools 装配不含 mcp__ 前缀工具)。"
        ),
    )
    mcp_timeout_default_sec: int = Field(
        default=60, alias="MCP_TIMEOUT_DEFAULT_SEC", gt=0,
        description=(
            "MCP tool 全局默认 timeout(秒)。mcp.json 每个 server 可 timeout 字段"
            "覆盖。硬上限沿用 tool_timeout_max_sec。默认 60s(网络 tool 平均比"
            "本地慢,内置 30s 不够用)。"
        ),
    )
    mcp_connect_timeout_sec: int = Field(
        default=15, alias="MCP_CONNECT_TIMEOUT_SEC", gt=0,
        description=(
            "单个 MCP server 的连接超时(秒)。区别于 mcp_timeout_default_sec"
            "(那是工具调用超时=工具跑多久)。连接应该快(stdio 起子进程 / http "
            "握手),15s 连不上就放弃并标 failed,不拖累启动。mcp.json 每 server "
            "的 timeout 字段若设置则覆盖本值。"
        ),
    )
    mcp_debug: bool = Field(
        default=False, alias="MCP_DEBUG",
        description=(
            "MCP 详细日志。等价 --mcp-debug flag(cli 优先)。True → banner"
            "失败时展开 traceback 到台面,logs/mcp/*.log 保留完整 stderr 输出。"
        ),
    )
    subagent_timeout_default_sec: float = Field(
        default=300.0, alias="SUBAGENT_TIMEOUT_DEFAULT_SEC", gt=0,
        description=(
            "subagent 单次调用的默认 timeout(秒)。默认 300s(5min)—— subagent "
            "通常做 5-50 步子任务,比普通 tool 慢一个数量级。spawn_subagent 工具外层 "
            "wrap_tool 用本值做 asyncio.wait_for;若 subagent 撞 timeout,wrap_tool "
            "把 TimeoutError 转成 ToolError,再由 LangGraph 转成 error ToolMessage "
            "返回主 LLM(不走 executor 内部的 XML error 分支——那条路径不可达)。"
        ),
    )

    llm_http_capture_enabled: bool = Field(
        default=False, alias="LLM_HTTP_CAPTURE_ENABLED"
    )
    llm_http_capture_dir: str = Field(
        default="logs/http", alias="LLM_HTTP_CAPTURE_DIR"
    )

    model_context_window: int | None = Field(
        default=None, alias="MODEL_CONTEXT_WINDOW", gt=0,
        description=(
            "覆写 effective_context_window() 查询。"
            "未设则查 model_specs registry, 再 fallback 128K + warning。"
        ),
    )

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

    def effective_context_window(self) -> int:
        """返回本会话假设的上下文窗口 (tokens)。

        优先级:
            1. .env / MODEL_CONTEXT_WINDOW 显式设置
            2. model_specs registry 前缀匹配命中
            3. 兜底 _DEFAULT_CONTEXT_WINDOW (128K) + 一次性 warning

        warning 进程级去重 (_emit_unknown_model_warning_once 是 lru_cache),
        切 model 后会再警告一次 (符合直觉)。
        """
        if self.model_context_window is not None:
            return self.model_context_window
        # 延迟导入避免 settings ↔ llm 包循环依赖
        from agent_lg.llm.model_specs import get_model_spec  # noqa: PLC0415

        spec = get_model_spec(self.llm_model_id)
        if spec is not None:
            return spec.context_window
        _emit_unknown_model_warning_once(self.llm_model_id)
        return _DEFAULT_CONTEXT_WINDOW

    def compact_threshold_tokens(self) -> int:
        """触发线(tokens) = 上下文窗口 - buffer。

        16K 窗口 + 20K buffer → -4K (每次都触发,合理:小窗口本就该频繁压缩)。
        128K 窗口 + 20K → 108K。200K + 20K → 180K。
        """
        return self.effective_context_window() - self.compact_buffer_tokens

    def effective_tail_budget(self) -> int:
        """返回实际生效的 tail_budget_tokens。

        优先级: .env / TAIL_BUDGET_TOKENS 显式 → min(8_000, ctx//4)。
        """
        if self.tail_budget_tokens is not None:
            return self.tail_budget_tokens
        return min(8_000, self.effective_context_window() // 4)


_DEFAULT_CONTEXT_WINDOW = 128_000


@lru_cache(maxsize=None)
def _emit_unknown_model_warning_once(model_id: str) -> None:
    """同一 model_id 进程内只警告一次。lru_cache 参数 = model_id 自然去重。"""
    logging.getLogger(__name__).warning(
        "model %r 未在 model_specs 注册表中, 用 fallback context_window=%d。"
        "可在 .env 设 MODEL_CONTEXT_WINDOW=N 覆写。",
        model_id,
        _DEFAULT_CONTEXT_WINDOW,
    )


@lru_cache(maxsize=None)
def _emit_deprecated_alias_warning_once(env_name: str, new_name: str) -> None:
    """同一 env_name 进程内只警告一次。lru_cache 参数自然去重。"""
    logging.getLogger(__name__).warning(
        "%s is deprecated, use %s. 兼容期将在下一发布周期(方向 8)结束。",
        env_name,
        new_name,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """加载并缓存 Settings。env 缺失或非法时抛 ConfigError 而非 ValidationError。"""
    deprecated_pairs = (
        ("PRUNE_TOOL_OUTPUT_MAX_CHARS", "TOOL_OUTPUT_MAX_CHARS_FOR_LLM"),
        ("PRUNE_PROTECTED_TOOLS", "PROTECTED_TOOLS_FOR_LLM"),
    )
    for old, new in deprecated_pairs:
        if os.environ.get(old) is not None and os.environ.get(new) is None:
            _emit_deprecated_alias_warning_once(old, new)
    try:
        return Settings()  # type: ignore[call-arg]
    except ValidationError as exc:
        raise ConfigError(f"failed to load settings: {exc}") from exc
