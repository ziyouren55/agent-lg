"""compact 触发与切点选择。纯函数，不做 I/O。"""
from __future__ import annotations

from agent_lg.compaction.estimate import estimate_chars
from agent_lg.transcript.parts import Part


def should_compact(transcript: list[Part], *, trigger_chars: int) -> bool:
    """估算字数 > trigger_chars 时返回 True。严格大于。"""
    if not transcript:
        return False
    return estimate_chars(transcript) > trigger_chars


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
