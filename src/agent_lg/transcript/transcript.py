"""Transcript:list[Part] 的只读 view + 状态增量构造器。

state 里始终存 list[Part];Transcript 只在业务边界临时构造,持有 list 引用,
不复制不重组。读侧方法封装领域查询;写侧 delta() 造 LangGraph reducer 能消费
的字典字面量。

设计见 mydocs/specs/2026-06-04-transcript-view-class-design.md。
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage

from ._internal import (
    _SUMMARY_WRAPPER,
    _cancelled_to_system_message,
    _collect_following_tool_calls,
    _make_ai_message,
    _map_tool_status,
)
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

if TYPE_CHECKING:
    from agent_lg.graphs.state import ReactState


@dataclass(frozen=True)
class Transcript:
    """list[Part] 的只读 view + LangGraph 状态增量构造器。"""

    parts: list[Part] = field(default_factory=list)

    # ---- 构造 ----

    @classmethod
    def from_state(cls, state: "ReactState") -> "Transcript":
        """从 ReactState 拿出 transcript 字段包装成 view。"""
        return cls(parts=list(state.get("transcript") or []))

    @classmethod
    def from_parts(cls, parts: Sequence[Part]) -> "Transcript":
        """从任意 Part 序列构造（archive 读出、测试 fixture 等）。"""
        return cls(parts=list(parts))

    # ---- 写侧:状态增量构造 ----

    @staticmethod
    def delta(*parts: Part) -> dict[str, list[Part]]:
        """造一个 LangGraph reducer 能消费的状态增量字典。

        用法:
            return Transcript.delta(Cancelled(...), StepFinish(...))
        等价于:
            return {"transcript": [Cancelled(...), StepFinish(...)]}
        """
        return {"transcript": list(parts)}

    # ---- 读侧:领域查询 ----

    def orphan_tool_calls(self) -> list[ToolCall]:
        """找悬空的 ToolCall（有 ToolCall 但没配对 ToolResult）。"""
        paired: set[str] = set()
        orphans_reverse: list[ToolCall] = []
        for part in reversed(self.parts):
            if isinstance(part, ToolResult):
                paired.add(part.tool_call_id)
            elif isinstance(part, ToolCall):
                if part.tool_call_id not in paired:
                    orphans_reverse.append(part)
        orphans_reverse.reverse()
        return orphans_reverse

    def filter_compacted(self) -> "Transcript":
        """按最近 Compaction 锚点裁掉头部,返回新 Transcript([summary?, *tail])。

        设计要点:只看 Compaction 类型,不读其他 Part 内容;新增 Part 类型不影响这里。
        """
        transcript = self.parts
        if not transcript:
            return self

        anchor: Compaction | None = None
        anchor_idx: int | None = None
        for i in range(len(transcript) - 1, -1, -1):
            p = transcript[i]
            if isinstance(p, Compaction):
                anchor = p
                anchor_idx = i
                break
        if anchor is None or anchor_idx is None:
            return self

        tail_start_idx: int | None = None
        for i, part in enumerate(transcript):
            if part.id == anchor.tail_start_id:
                tail_start_idx = i
                break
        if tail_start_idx is None:
            return self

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
            return Transcript(parts=[summary, *tail])
        return Transcript(parts=list(tail))

    def to_messages(self) -> list[BaseMessage]:
        """裸投影,不做 compaction 过滤。tools 节点 derived_messages 用这个。

        分组规则:
          - 扫到 AssistantText 时往后看,连续的 ToolCall 都属于同一个 AIMessage
          - 遇到 UserText / ToolResult / StepFinish 关闭分组
          - StepStart 透明（出现在中间不打断分组）
          - 仅 ToolCall（前面无 AssistantText）合成 AIMessage(content="", tool_calls=...)
        """
        transcript = self.parts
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

    def derive_for_llm(self) -> list[BaseMessage]:
        """LLM 视图:filter_compacted 后投影。

        不做协议合法化。调用方应在结果上显式调
        `agent_lg.llm.compat.prepare_messages(msgs, provider=...)`。
        """
        return self.filter_compacted().to_messages()

    def derive_for_reflect(self) -> list[BaseMessage]:
        """reflect 节点视图。当前实现 = derive_for_llm。"""
        return self.derive_for_llm()

    # ---- 容器 dunder ----

    def __iter__(self) -> Iterator[Part]:
        return iter(self.parts)

    def __len__(self) -> int:
        return len(self.parts)
