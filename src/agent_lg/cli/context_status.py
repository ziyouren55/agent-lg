"""上下文用量小描述 — REPL 底栏渲染数据 + 格式化纯函数。

bottom_toolbar 的 callable 是同步的 (prompt_toolkit 协议),
所以 ContextStatus 是个 frozen dataclass 由 REPL 在 turn 结束后
预先填好,toolbar callable 同步读快照即可。

format_toolbar 返回 prompt_toolkit FormattedText 兼容格式 —
list[(style_str, text)],pt 会把每段按 style 染色拼起来。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ContextStatus:
    """单次 turn 结束后的上下文快照。

    used_tokens: 上一轮 LLM 真实回报的 input_tokens, 或 chars/4 估算。
    total_tokens: settings.effective_context_window().
    threshold_tokens: settings.compact_threshold_tokens(), 用户能看出
                     还差多远会触发 compact。
    is_estimated: True = used_tokens 来自 chars/4 估算 (provider 不返
                  usage_metadata 的降级路径); False = 真 input_tokens。
                  toolbar 在 estimated 路径加 "估算" 标记, 提醒用户
                  数据可能有 ±20% 误差。
    """

    used_tokens: int
    total_tokens: int
    threshold_tokens: int
    is_estimated: bool = False

    @property
    def percent(self) -> float:
        """used / total 百分比, 范围 [0, 100]。

        - total=0 兜底返 0% 不抛 ZeroDivisionError (异常配置不该让 REPL 炸)
        - used > total 兜底夹紧到 100% (chars/4 估算可能短暂超线)
        """
        if self.total_tokens <= 0:
            return 0.0
        raw = (self.used_tokens / self.total_tokens) * 100.0
        return min(raw, 100.0)


def format_toolbar(status: ContextStatus) -> list[tuple[str, str]]:
    """渲染 bottom_toolbar 文本,按 percent 三档变色。

    阈值: <60% ansigray / 60-90% yellow / >=90% red。
    返回 prompt_toolkit FormattedText 兼容格式 — list[(style, text)]。
    style 字符串走 pt 的 class spec (如 "fg:ansired bold"),非 rich 标记。

    is_estimated=True 时在数字前加 "~" 前缀 + "(估算)" 后缀, 让用户
    一眼看出当前数据来自降级路径而不是真 input_tokens。
    """
    pct = status.percent
    if pct >= 90.0:
        style = "fg:ansired bold"
    elif pct >= 60.0:
        style = "fg:ansiyellow"
    else:
        style = "fg:ansigray"

    if status.is_estimated:
        # ~ 是工程师常用的"约等于"标记,加上"(估算)"中文兜底,
        # 即使终端不渲染 unicode 用户也读得懂。
        body = (
            f"📊 上下文 ~{status.used_tokens:,} / {status.total_tokens:,} "
            f"({pct:.1f}%, 估算)  压缩阈值 {status.threshold_tokens:,}"
        )
    else:
        body = (
            f"📊 上下文 {status.used_tokens:,} / {status.total_tokens:,} "
            f"({pct:.1f}%)  压缩阈值 {status.threshold_tokens:,}"
        )
    return [(style, body)]
