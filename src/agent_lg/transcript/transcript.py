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

from agent_lg.media.blob import BlobStore

from ._internal import (
    _SUMMARY_WRAPPER,
    _cancelled_to_ai_message,
    _collect_following_tool_calls,
    _extract_unsupported_media,
    _file_part_block_or_placeholder,
    _make_ai_message,
    _map_tool_status,
    _synthetic_media_human_message,
    _tool_result_content_blocks,
)
from .parts import (
    AssistantText,
    Cancelled,
    Compaction,
    FilePart,
    Part,
    StepStart,
    ToolCall,
    ToolResult,
    TurnEnd,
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
            return Transcript.delta(Cancelled(...), TurnEnd(...))
        等价于:
            return {"transcript": [Cancelled(...), TurnEnd(...)]}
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

    def to_messages(
        self,
        protocol: str | None = None,
        blob_store: "BlobStore | None" = None,
    ) -> list[BaseMessage]:
        """裸投影,不做 compaction 过滤。tools 节点 derived_messages 用这个。

        protocol/blob_store 同时给出时,FilePart 投成 LangChain 中立多模态 block,
        且连续的 UserText + FilePart 合成一个 HumanMessage(content=blocks 列表)。
        两者为 None(文字路径 / tools 节点)时 FilePart 被跳过,文字投影逐字不变。

        分组规则(文字部分不变):
          - AssistantText 往后收连续 ToolCall 合成一个 AIMessage
          - UserText:若 media 模式且后随 FilePart,则本条 + 连续 FilePart 合成
            一个 block-list HumanMessage;否则纯 str HumanMessage
          - 独立 FilePart(前无 UserText):media 模式下自成 block-list HumanMessage;
            非 media 模式跳过
          - ToolResult / TurnEnd / StepStart / Cancelled 同原逻辑
        """
        media_mode = protocol is not None and blob_store is not None
        transcript = self.parts
        messages: list[BaseMessage] = []
        pending_openai_media: list[FilePart] = []

        def _flush_openai_media() -> None:
            # openai：连续 ToolMessage 段结束时，把累积的媒体统一挂一条 HumanMessage。
            # 防媒体 HumanMessage 夹在连续 ToolMessage 之间触发 OpenAI 400。
            if pending_openai_media:
                messages.append(
                    _synthetic_media_human_message(
                        pending_openai_media, protocol, blob_store  # type: ignore[arg-type]
                    )
                )
                pending_openai_media.clear()

        i = 0
        n = len(transcript)
        while i < n:
            part = transcript[i]
            if isinstance(part, UserText):
                i += 1
                if media_mode:
                    blocks: list[dict] = [{"type": "text", "text": part.content}]
                    while i < n and isinstance(transcript[i], FilePart):
                        blocks.append(
                            _file_part_block_or_placeholder(transcript[i], protocol, blob_store)
                        )
                        i += 1
                    if len(blocks) > 1:
                        messages.append(HumanMessage(content=blocks))
                    else:
                        messages.append(HumanMessage(content=part.content))
                else:
                    messages.append(HumanMessage(content=part.content))
                continue
            if isinstance(part, FilePart):
                if media_mode:
                    blocks = [_file_part_block_or_placeholder(part, protocol, blob_store)]
                    i += 1
                    while i < n and isinstance(transcript[i], FilePart):
                        blocks.append(
                            _file_part_block_or_placeholder(transcript[i], protocol, blob_store)
                        )
                        i += 1
                    messages.append(HumanMessage(content=blocks))
                else:
                    i += 1
                continue
            if isinstance(part, ToolResult):
                if media_mode and part.attachments:
                    tool_msg = ToolMessage(
                        content=_tool_result_content_blocks(part, protocol, blob_store),
                        tool_call_id=part.tool_call_id,
                        name=part.tool_name,
                        status=_map_tool_status(part.status),
                    )
                    messages.append(tool_msg)
                    # openai：媒体抽出累积，延到连续 ToolMessage 段结束统一 flush
                    # （见 _flush_openai_media）。anthropic：_extract 返 []，不累积
                    # （媒体已内联在 tool_result blocks 里）。
                    pending_openai_media.extend(
                        _extract_unsupported_media(part, protocol)
                    )
                else:
                    messages.append(ToolMessage(
                        content=part.content,
                        tool_call_id=part.tool_call_id,
                        name=part.tool_name,
                        status=_map_tool_status(part.status),
                    ))
                i += 1
                # 下一个 part 若不是 ToolResult，连续 tool 段结束 → flush
                if i >= n or not isinstance(transcript[i], ToolResult):
                    _flush_openai_media()
                continue
            if isinstance(part, (StepStart, TurnEnd)):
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
                messages.append(_cancelled_to_ai_message(part))
                i += 1
                continue
            i += 1
        return messages

    def derive_for_llm(
        self,
        protocol: str | None = None,
        blob_store: "BlobStore | None" = None,
    ) -> list[BaseMessage]:
        """LLM 视图:filter_compacted 后投影。

        protocol/blob_store 透传给 to_messages,让 FilePart 投成多模态 block。
        不做协议合法化。调用方应在结果上显式调 prepare_messages。
        """
        return self.filter_compacted().to_messages(protocol, blob_store)

    def derive_for_reflect(self) -> list[BaseMessage]:
        """reflect 节点视图。当前实现 = derive_for_llm。"""
        return self.derive_for_llm()

    # ---- 容器 dunder ----

    def __iter__(self) -> Iterator[Part]:
        return iter(self.parts)

    def __len__(self) -> int:
        return len(self.parts)
