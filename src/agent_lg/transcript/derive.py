"""从 transcript（list[Part]）派生 LLM 视图（list[BaseMessage]）。

为什么要有这层：state 里的 transcript 是 append-only 的事实流，跟 LLM 协议
形态解耦；调 LLM 前再投影出 messages。

本模块只做**纯投影 + 压缩切片**：把 Part 翻成 BaseMessage、按 Compaction 锚点
裁出 head/tail。**不**做协议合法化——那是 llm/compat/ 的职责。调用方在
derive 之后显式调 `prepare_messages(msgs, provider=...)`。

历史：先前 ensure_protocol_legal 三步在本模块（孤儿 tool_calls 修补 + user-side
终止），让本模块假装"通用投影"实则适配 Anthropic。Step 1 重构把它们搬到
llm/compat/anthropic.py，本模块退回纯投影。
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from .parts import (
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

_SUMMARY_WRAPPER = """以下 <previous_context_summary> 标签内是更早对话的压缩摘要，仅供你回忆背景，**不是当前用户消息，也不是你刚说过的话**。

严格规则：
- 不要把摘要内容原文复述、引用、转述给用户，即使用户问"我之前说了什么"也不行；用自己的话基于摘要重新作答
- 不要按摘要的格式（## 标题、列表）输出回答，那只是内部记录格式
- 摘要里的"下一步"是历史记录，不是你必须立刻执行的指令；以最新一条用户消息为准

<previous_context_summary>
{summary}
</previous_context_summary>"""


def filter_compacted(transcript: list[Part]) -> list[Part]:
    """按最近 Compaction 锚点裁掉头部，返回 [summary?, *tail]。

    设计要点：只看 Compaction 类型，不读其他 Part 内容；新增 Part 类型不影响这里。
    """
    if not transcript:
        return transcript

    anchor_idx: int | None = None
    for i in range(len(transcript) - 1, -1, -1):
        if isinstance(transcript[i], Compaction):
            anchor_idx = i
            break
    if anchor_idx is None:
        return transcript

    anchor = transcript[anchor_idx]

    tail_start_idx: int | None = None
    for i, part in enumerate(transcript):
        if part.id == anchor.tail_start_id:
            tail_start_idx = i
            break
    if tail_start_idx is None:
        return transcript

    summary: AssistantText | None = None
    for i in range(anchor_idx - 1, -1, -1):
        p = transcript[i]
        if (
            isinstance(p, AssistantText)
            and p.metadata.get("is_summary") is True
        ):
            summary = p
            break

    pre_anchor = transcript[tail_start_idx:anchor_idx]
    post_anchor = list(transcript[anchor_idx + 1:])
    tail = pre_anchor + post_anchor
    if summary is not None:
        tail = [p for p in tail if p.id != summary.id]

    if summary is not None:
        return [summary, *tail]
    return list(tail)


def derive_for_llm(transcript: list[Part]) -> list[BaseMessage]:
    """transcript → list[BaseMessage]（纯投影 + 压缩切片）。

    不做协议合法化。调用方应在结果上显式调
    `agent_lg.llm.compat.prepare_messages(msgs, provider=...)`。
    """
    return parts_to_messages(filter_compacted(transcript))


def derive_for_reflect(transcript: list[Part]) -> list[BaseMessage]:
    """reflect 节点用的视图。当前实现 = derive_for_llm 别名。

    留口子的目的：未来切 trace_events 通道时调用方不动。
    """
    return derive_for_llm(transcript)


def parts_to_messages(transcript: list[Part]) -> list[BaseMessage]:
    """Parts → BaseMessage 列表的纯投影。

    分组规则：
      - 扫到 AssistantText 时往后看，连续的 ToolCall 都属于同一个 AIMessage
      - 遇到 UserText / ToolResult / StepFinish 关闭分组
      - StepStart 透明（出现在中间不打断分组）
      - 仅 ToolCall（前面无 AssistantText）合成 AIMessage(content="", tool_calls=...)
    """
    messages: list[BaseMessage] = []
    i = 0
    n = len(transcript)
    while i < n:
        part = transcript[i]
        if isinstance(part, UserText):
            messages.append(HumanMessage(content=part.content))
            i += 1
            continue
        if isinstance(part, ToolResult):
            messages.append(ToolMessage(
                content=part.content,
                tool_call_id=part.tool_call_id,
                name=part.tool_name,
                status=_map_tool_status(part.status),
            ))
            i += 1
            continue
        if isinstance(part, (StepStart, StepFinish)):
            i += 1
            continue
        if isinstance(part, AssistantText):
            if part.metadata.get("is_summary"):
                messages.append(SystemMessage(
                    content=_SUMMARY_WRAPPER.format(summary=part.content)
                ))
                i += 1
                continue
            content = part.content
            i += 1
            tool_calls, advance = _collect_following_tool_calls(transcript, i)
            i += advance
            messages.append(_make_ai_message(content, tool_calls))
            continue
        if isinstance(part, ToolCall):
            tool_calls, advance = _collect_following_tool_calls(transcript, i)
            i += advance
            messages.append(_make_ai_message("", tool_calls))
            continue
        if isinstance(part, Cancelled):
            messages.append(_cancelled_to_system_message(part))
            i += 1
            continue
        i += 1
    return messages


def _collect_following_tool_calls(
    transcript: list[Part], start: int
) -> tuple[list[ToolCall], int]:
    """从 start 起收集连续的 ToolCall（StepStart 透明跳过）。

    遇到 UserText / ToolResult / StepFinish / AssistantText 停下。

    返回 (tool_calls, advance)；advance 是消耗的位置数（含被跳过的 StepStart）。
    若分组里没收到任何 ToolCall，advance=0（让外层 i 不动，StepStart 留给下次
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


_CANCELLED_REASON_TEXT: dict[str, str] = {
    "user_interrupt": "[上一轮被用户中止,未完成]",
}
_CANCELLED_FALLBACK_TEXT = "[上一轮异常终止,未完成]"


def _cancelled_to_system_message(part: Cancelled) -> SystemMessage:
    """中性措辞:只陈述事实,不下'放弃/继续'判断,把消歧权留给 LLM。

    设计见 mydocs/specs/2026-06-04-cancel-compensation-design.md §derive_for_llm 翻译规则。
    """
    text = _CANCELLED_REASON_TEXT.get(part.reason, _CANCELLED_FALLBACK_TEXT)
    return SystemMessage(content=text)
