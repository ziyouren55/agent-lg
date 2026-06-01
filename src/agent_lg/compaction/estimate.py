"""字数估算：transcript → 字符数。MVP 用 chars/4 粗估 token，不接 tiktoken。"""
from __future__ import annotations

import json

from agent_lg.transcript.parts import (
    AssistantText,
    Compaction,
    Part,
    StepFinish,
    StepStart,
    ToolCall,
    ToolResult,
    UserText,
)


def estimate_chars(transcript: list[Part]) -> int:
    """累加 transcript 里"喂给模型会变成 token 的可见文本"。

    StepStart/StepFinish/Compaction 自身不计；其他 Part 计 content + name + args。
    """
    total = 0
    for part in transcript:
        if isinstance(part, (UserText, AssistantText)):
            total += len(part.content)
        elif isinstance(part, ToolCall):
            total += len(part.tool_name)
            try:
                total += len(json.dumps(part.args, ensure_ascii=False))
            except (TypeError, ValueError):
                total += len(str(part.args))
        elif isinstance(part, ToolResult):
            total += len(part.content)
        elif isinstance(part, (StepStart, StepFinish, Compaction)):
            continue
    return total
