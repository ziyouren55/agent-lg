"""字数估算：transcript → 字符数。避免引入 tiktoken 依赖，当前阶段 chars/4 粗估精度足够。"""
from __future__ import annotations

import json

from agent_lg.transcript.parts import (
    AssistantText,
    Cancelled,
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

    StepStart/StepFinish/Compaction/Cancelled 自身不计；其他 Part 计 content + name + args。
    """
    total = 0
    for part in transcript:
        if isinstance(part, (UserText, AssistantText)):
            total += len(part.content)
        elif isinstance(part, ToolCall):
            total += len(part.tool_name)
            total += len(json.dumps(part.args, ensure_ascii=False))
        elif isinstance(part, ToolResult):
            total += len(part.content)
        elif isinstance(part, (StepStart, StepFinish, Compaction, Cancelled)):
            pass
        else:
            raise TypeError(f"estimate_chars: unhandled Part type {type(part).__name__}")
    return total
