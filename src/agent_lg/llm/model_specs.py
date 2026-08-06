"""模型规格注册表：model_id → context_window。

只放本期需要的字段（context_window）。后续若要 max_output_tokens、pricing
等，再扩 ModelSpec dataclass。

匹配策略：正则匹配,按 _SPECS 列表顺序取首个命中。同一 model_id 可能匹配
多条时,把更具体的写在前面 (e.g. "gpt-4o-mini" 写在 "gpt-4o" 前)。

正则统一带可选前缀 r'^(.+--)?' 兼容 LiteLLM 网关命名 (anthropic--claude-X);
另针对 LiteLLM 反转命名 (claude-<minor>-<size>) 加专门 pattern。

未命中且 .env 未覆写时由 Settings.effective_context_window() 兜底
128K + 一次性 warning。
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    model_id: str            # 注册表稳定标识 (用于 logging / 测试断言)
    context_window: int      # 总上下文窗口 (input + output 合计)
    pattern: re.Pattern[str] # 匹配 model_id 的正则


def _spec(model_id: str, pattern: str, context_window: int) -> ModelSpec:
    return ModelSpec(
        model_id=model_id,
        context_window=context_window,
        pattern=re.compile(pattern),
    )


# 顺序很重要: 长前缀 / 更具体的型号写在前面 (如 "gpt-4o-mini" 在 "gpt-4o" 前)。
# 所有正则统一带可选前缀 (.+--)? 兼容 LiteLLM 网关命名 anthropic--claude-X。
_SPECS: list[ModelSpec] = [
    # === OpenAI ===
    # GPT-5.x（mini 在 base 前；5.5/5.4 = 1.05M，5/5-mini = 400K）
    _spec("gpt-5.5", r"^(.+--)?gpt-5\.5(-.*)?$", 1_050_000),
    _spec("gpt-5.4", r"^(.+--)?gpt-5\.4(-.*)?$", 1_050_000),
    _spec("gpt-5-mini", r"^(.+--)?gpt-5-mini(-.*)?$", 400_000),
    _spec("gpt-5", r"^(.+--)?gpt-5(-.*)?$", 400_000),
    # GPT-4.1（mini 在 base 前；精确 1_047_576）
    _spec("gpt-4.1-mini", r"^(.+--)?gpt-4\.1-mini(-.*)?$", 1_047_576),
    _spec("gpt-4.1", r"^(.+--)?gpt-4\.1(-.*)?$", 1_047_576),
    _spec("gpt-4o-mini", r"^(.+--)?gpt-4o-mini(-.*)?$", 128_000),
    _spec("gpt-4o", r"^(.+--)?gpt-4o(-.*)?$", 128_000),

    # === Anthropic ===
    # 1M 具体 pattern 必须在 200K 兜底前。Opus 4.6/4.7/4.8 + Sonnet 4.6 = 1M。
    # 正向命名（claude-opus-4.8）
    _spec("claude-opus-4-1m", r"^(.+--)?claude-opus-4\.(6|7|8)(-.*)?$", 1_000_000),
    _spec("claude-sonnet-4-6-1m", r"^(.+--)?claude-sonnet-4\.6(-.*)?$", 1_000_000),
    # 反转命名（claude-4.8-opus）
    _spec("claude-4-opus-1m-rev", r"^(.+--)?claude-4\.(6|7|8)-opus$", 1_000_000),
    _spec("claude-4-sonnet-1m-rev", r"^(.+--)?claude-4\.6-sonnet$", 1_000_000),
    # 官方命名 4.x（其余 = 200K）
    _spec("claude-opus-4", r"^(.+--)?claude-opus-4(\.\d+)?(-.*)?$", 200_000),
    _spec("claude-sonnet-4", r"^(.+--)?claude-sonnet-4(\.\d+)?(-.*)?$", 200_000),
    _spec("claude-haiku-4", r"^(.+--)?claude-haiku-4(\.\d+)?(-.*)?$", 200_000),
    # 反转命名 4.x 兜底（其余 = 200K）
    _spec("claude-4-litellm-reversed", r"^(.+--)?claude-4(\.\d+)?-(opus|sonnet|haiku)$", 200_000),
    # Claude 3.5
    _spec("claude-3-5-sonnet", r"^(.+--)?claude-3-5-sonnet(-.*)?$", 200_000),
    _spec("claude-3-5-haiku", r"^(.+--)?claude-3-5-haiku(-.*)?$", 200_000),

    # === Gemini（全 1_048_576）===
    _spec("gemini", r"^(.+--)?gemini-(2\.5|3\.1|3\.5)-(pro|flash|flash-lite)$", 1_048_576),

    # === Perplexity（pro 在 base 前）===
    _spec("sonar-pro", r"^(.+--)?sonar-pro$", 200_000),
    _spec("sonar", r"^(.+--)?sonar$", 131_072),
]


def get_model_spec(model_id: str) -> ModelSpec | None:
    """按 _SPECS 顺序找首个 pattern 命中项。未命中返回 None。"""
    for spec in _SPECS:
        if spec.pattern.match(model_id):
            return spec
    return None


# Import-time 自检: 防止手滑导致 model_id 重复 (虽然不影响匹配,但 logging 会混乱)。
_seen_ids = [s.model_id for s in _SPECS]
assert len(_seen_ids) == len(set(_seen_ids)), \
    f"_SPECS 有重复 model_id: {_seen_ids}"
