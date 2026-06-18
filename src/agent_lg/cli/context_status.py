"""上下文用量小描述 — REPL 底栏渲染数据 + 格式化纯函数。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ContextStatus:
    """单次 turn 结束后的上下文快照。

    precision:
        "real"      — used_tokens 来自 LLM usage_metadata, 100% 准
        "tokenizer" — tiktoken cl100k_base + 校准系数, 误差 ±10%
        "chars"     — chars/4 兜底, 误差约 -60%
    is_estimated: 兼容 property — precision != 'real'
    """

    used_tokens: int
    total_tokens: int
    threshold_tokens: int
    precision: Literal["real", "tokenizer", "chars"] = "real"

    @property
    def is_estimated(self) -> bool:
        return self.precision != "real"

    @property
    def percent(self) -> float:
        if self.total_tokens <= 0:
            return 0.0
        return min((self.used_tokens / self.total_tokens) * 100.0, 100.0)


def format_toolbar(status: ContextStatus) -> list[tuple[str, str]]:
    """渲染 bottom_toolbar 文本,按 percent 三档变色,按 precision 加标记。"""
    pct = status.percent
    if pct >= 90.0:
        style = "fg:ansired bold"
    elif pct >= 60.0:
        style = "fg:ansiyellow"
    else:
        style = "fg:ansigray"

    threshold_str = f"  压缩阈值 {status.threshold_tokens:,}"

    if status.precision == "real":
        body = (
            f"📊 上下文 {status.used_tokens:,} / {status.total_tokens:,} "
            f"({pct:.1f}%){threshold_str}"
        )
    elif status.precision == "tokenizer":
        body = (
            f"📊 上下文 ~{status.used_tokens:,} / {status.total_tokens:,} "
            f"({pct:.1f}%, tiktoken){threshold_str}"
        )
    else:  # chars
        body = (
            f"📊 上下文 ~{status.used_tokens:,} / {status.total_tokens:,} "
            f"({pct:.1f}%, 粗估){threshold_str}"
        )
    return [(style, body)]
