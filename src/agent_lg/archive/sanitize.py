"""扫 transcript 末尾孤儿 ToolCall,追 synthetic ToolResult(status='cancelled')。

resume 加载路径和未来 web 展示都可复用。语义对齐运行时 cancel_compensation:
上次 REPL 异常退出留下的孤儿 ToolCall,视同"用户取消了它"。

**注意 status 值**:项目 ``ToolResult.status`` 定义为
``Literal["ok", "error", "cancelled"]``(transcript/parts.py:38)。REPL 现有
`_cancel_current_turn` 用的是 ``"error"`` + ``[CANCELLED]`` content。resume
场景语义更明确 —— 用户不是主动取消,是异常退出,但从工具的视角看结果是
"未完成 / 被丢弃",与 cancel 同类,选 ``"cancelled"`` 更贴切。
"""
from __future__ import annotations

from agent_lg.transcript import Part, ToolResult, Transcript

_RESUME_CANCELLED_CONTENT = (
    "[RESUMED] Previous session ended unexpectedly; this tool call was not completed."
)


def sanitize_transcript(parts: list[Part]) -> tuple[list[Part], list[Part]]:
    """扫末尾孤儿 ToolCall,追 synthetic ToolResult(status='cancelled')。

    Args:
        parts: 从 archive 反序列化出来的 transcript 完整列表。

    Returns:
        (full_after_sanitize, appended_synthetic_parts):
        - full: 原 parts + 新增 synthetic
        - appended: 只包含新增 synthetic parts;无孤儿则空 list

        调用方拿 full 灌回 checkpointer,拿 appended 落盘 archive JSONL。
    """
    view = Transcript.from_parts(parts)
    orphans = view.orphan_tool_calls()
    if not orphans:
        return list(parts), []

    synthetic: list[Part] = [
        ToolResult(
            tool_call_id=oc.tool_call_id,
            tool_name=oc.tool_name,
            content=_RESUME_CANCELLED_CONTENT,
            status="cancelled",
        )
        for oc in orphans
    ]
    return list(parts) + synthetic, synthetic
