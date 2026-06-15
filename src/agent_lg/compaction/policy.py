"""compact 触发与切点选择。纯函数，不做 I/O。"""
from __future__ import annotations

from agent_lg.compaction.estimate import estimate_chars
from agent_lg.transcript.parts import Part


def should_compact(
    *,
    last_input_tokens: int,
    transcript: list[Part],
    threshold_tokens: int,
) -> bool:
    """触发判定。

    优先用真实 input_tokens(来自上一次 LLM call 的 usage_metadata)。
    缺失时(首轮 LLM call 前 / provider 不返 usage / 异常)用 chars/4 估算降级。

    threshold_tokens 由调用方从 settings.compact_threshold_tokens() 注入；
    policy 层不读 settings,保持函数纯。

    边界:last_input_tokens >= threshold_tokens 即触发(包含相等,与方向 4
    `tail_budget_tokens` 的 `>=` 边界保持一致)。
    """
    if last_input_tokens > 0:
        return last_input_tokens >= threshold_tokens
    return estimate_chars(transcript) // 4 >= threshold_tokens


def pick_split_point(transcript: list[Part], *, preserve_chars: int) -> int:
    """从右往左累加字数，找让"保留尾部字数 >= preserve_chars"的最左 tail 起点。

    返回 idx：transcript[idx:] 是保留尾部，transcript[:idx] 是要压缩的头部。
    transcript 总字数不到 preserve_chars 时返回 0（什么都不压）。
    """
    if not transcript:
        return 0
    total = 0
    for i in range(len(transcript) - 1, -1, -1):
        total += estimate_chars([transcript[i]])
        if total >= preserve_chars:
            return i
    return 0
