"""archive Part 序列 → 历史帧投影（spec §3.4 决策 A）。

历史与实时共用前端渲染路径：历史加载也吐一串 frames.py 的帧，前端一套
switch(type) 全吃。历史是 Part 粒度（无 token 增量），AssistantText 作完整
AnswerEndFrame 回放，不逐字。
"""

from __future__ import annotations

from agent_lg.transcript.parts import (
    AssistantText,
    Part,
    ToolCall,
    ToolResult,
    UserText,
)
from agent_lg.web.frames import (
    AnswerEndFrame,
    Frame,
    ToolCallFrame,
    ToolResultFrame,
    UserFrame,
)


def _summary(name: str, args: dict[str, object]) -> str:
    """把工具调用参数格式化成单行摘要，用于 ToolCallFrame.summary。"""
    if not args:
        return f"{name}()"
    return f"{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})"


def project_history(parts: list[Part], session_id: str) -> list[Frame]:
    """把 archive Part 序列投影成历史帧。

    映射规则：
    - UserText → UserFrame
    - AssistantText → AnswerEndFrame（完整文本，不逐字）
    - ToolCall → ToolCallFrame
    - ToolResult → ToolResultFrame
    - StepStart / TurnEnd / Compaction / Cancelled：历史不回放，跳过
    """
    frames: list[Frame] = []
    seq = 0

    def _emit(cls: type[Frame], **payload: object) -> None:
        nonlocal seq
        frames.append(cls(session_id=session_id, seq=seq, **payload))  # type: ignore[call-arg]
        seq += 1

    for part in parts:
        if isinstance(part, UserText):
            _emit(UserFrame, text=part.content)
        elif isinstance(part, AssistantText):
            _emit(AnswerEndFrame, markdown=part.content)
        elif isinstance(part, ToolCall):
            _emit(
                ToolCallFrame,
                tool_call_id=part.tool_call_id,
                name=part.tool_name,
                summary=_summary(part.tool_name, part.args),
            )
        elif isinstance(part, ToolResult):
            _emit(
                ToolResultFrame,
                tool_call_id=part.tool_call_id,
                name=part.tool_name,
                content=part.content,
                status=part.status,
            )
        # StepStart / TurnEnd / Compaction / Cancelled：历史不回放，跳过

    return frames
