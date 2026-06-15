"""模型规格注册表：model_id → context_window。

只放本期需要的字段（context_window）。后续若要 max_output_tokens、pricing
等，再扩 ModelSpec dataclass。

匹配策略：前缀匹配，取最长前缀命中项。这样 gpt-4o-mini-2024-07-18 能命中
gpt-4o-mini，避免每出一个日期版本就改注册表。

未命中且 .env 未覆写时由 Settings.effective_context_window() 兜底
128K + 一次性 warning。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    model_id: str            # 注册表 key, 匹配时作前缀
    context_window: int      # 总上下文窗口 (input + output 合计)


_SPECS: dict[str, ModelSpec] = {
    "gpt-4o-mini":            ModelSpec("gpt-4o-mini", 128_000),
    "gpt-4o":                 ModelSpec("gpt-4o", 128_000),
    "gpt-4.1-mini":           ModelSpec("gpt-4.1-mini", 1_000_000),
    "gpt-4.1":                ModelSpec("gpt-4.1", 1_000_000),
    "claude-3-5-sonnet":      ModelSpec("claude-3-5-sonnet", 200_000),
    "claude-3-5-haiku":       ModelSpec("claude-3-5-haiku", 200_000),
    "claude-sonnet-4":        ModelSpec("claude-sonnet-4", 200_000),
    "claude-opus-4":          ModelSpec("claude-opus-4", 200_000),
    "claude-haiku-4":         ModelSpec("claude-haiku-4", 200_000),
}


def get_model_spec(model_id: str) -> ModelSpec | None:
    """前缀匹配, 取最长命中项。未命中返回 None。"""
    candidates = [k for k in _SPECS if model_id.startswith(k)]
    if not candidates:
        return None
    longest = max(candidates, key=len)
    return _SPECS[longest]


# Import-time 自检: 防止手滑导致 key 和 model_id 不一致, 让 caller 拿到错误 model_id。
assert all(k == v.model_id for k, v in _SPECS.items()), \
    "_SPECS key 必须与 ModelSpec.model_id 一致"
