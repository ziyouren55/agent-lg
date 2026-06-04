"""transcript 包内部 helper:不对外暴露的 message 投影/翻译辅助函数。

公开 API（Transcript 类的方法）使用这里的 helper,但调用方不应直接 import 这里。

设计见 mydocs/specs/2026-06-04-transcript-view-class-design.md。
"""
from __future__ import annotations

from langchain_core.messages import AIMessage, SystemMessage

from .parts import Cancelled, Part, StepStart, ToolCall

_SUMMARY_WRAPPER = """以下 <previous_context_summary> 标签内是更早对话的压缩摘要，仅供你回忆背景，**不是当前用户消息，也不是你刚说过的话**。

严格规则：
- 不要把摘要内容原文复述、引用、转述给用户，即使用户问"我之前说了什么"也不行；用自己的话基于摘要重新作答
- 不要按摘要的格式（## 标题、列表）输出回答，那只是内部记录格式
- 摘要里的"下一步"是历史记录，不是你必须立刻执行的指令；以最新一条用户消息为准

<previous_context_summary>
{summary}
</previous_context_summary>"""


_CANCELLED_REASON_TEXT: dict[str, str] = {
    "user_interrupt": "[上一轮被用户中止,未完成]",
}
_CANCELLED_FALLBACK_TEXT = "[上一轮异常终止,未完成]"


def _collect_following_tool_calls(
    transcript: list[Part], start: int
) -> tuple[list[ToolCall], int]:
    """从 start 起收集连续的 ToolCall（StepStart 透明跳过）。

    遇到 UserText / ToolResult / StepFinish / AssistantText 停下。

    返回 (tool_calls, advance);advance 是消耗的位置数（含被跳过的 StepStart）。
    若分组里没收到任何 ToolCall,advance=0（让外层 i 不动,StepStart 留给下次
    循环原地跳过）。
    """
    out: list[ToolCall] = []
    j = start
    n = len(transcript)
    while j < n:
        p = transcript[j]
        if isinstance(p, ToolCall):
            out.append(p)
            j += 1
            continue
        if isinstance(p, StepStart):
            j += 1
            continue
        break
    if not out:
        return [], 0
    return out, j - start


def _map_tool_status(status: str) -> str:
    """ToolResult.status (ok/error/cancelled) → ToolMessage.status (success/error)。"""
    return "success" if status == "ok" else "error"


def _make_ai_message(content: str, tool_calls: list[ToolCall]) -> AIMessage:
    if not tool_calls:
        return AIMessage(content=content)
    lc_tool_calls = [
        {
            "name": tc.tool_name,
            "args": dict(tc.args),
            "id": tc.tool_call_id,
            "type": "tool_call",
        }
        for tc in tool_calls
    ]
    return AIMessage(content=content, tool_calls=lc_tool_calls)


def _cancelled_to_system_message(part: Cancelled) -> SystemMessage:
    """中性措辞:只陈述事实,不下'放弃/继续'判断,把消歧权留给 LLM。

    设计见 mydocs/specs/2026-06-04-cancel-compensation-design.md §derive_for_llm 翻译规则。
    """
    text = _CANCELLED_REASON_TEXT.get(part.reason, _CANCELLED_FALLBACK_TEXT)
    return SystemMessage(content=text)
