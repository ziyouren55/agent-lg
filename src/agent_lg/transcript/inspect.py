from .parts import Part, ToolCall, ToolResult


def find_orphan_tool_calls(transcript: list[Part]) -> list[ToolCall]:
    paired: set[str] = set()
    orphans_reverse: list[ToolCall] = []
    for part in reversed(transcript):
        if isinstance(part, ToolResult):
            paired.add(part.tool_call_id)
        elif isinstance(part, ToolCall):
            if part.tool_call_id not in paired:
                orphans_reverse.append(part)
    orphans_reverse.reverse()
    return orphans_reverse
