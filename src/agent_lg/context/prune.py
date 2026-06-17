"""Part 层 ToolResult 截断 prune。纯函数,无副作用。

算法:
1. 找所有 UserText 索引;<= keep_turns 个 → 原样返回
2. keep_turns=0 → tail_start=len(parts)(全部进 head)
   keep_turns>0 → tail_start = user_indices[-keep_turns]
3. head = parts[:tail_start],tail = parts[tail_start:]
4. 对 head 里的非保护 ToolResult 按 tool_output_max_chars 截断 content;
   保护名单(默认 task_write)整条不动;非 ToolResult Part 原样保留
5. 返回 head + tail 与 PruneStats

keep_turns 语义:
  keep_turns=2  主路径:最近 2 个 UserText 起点之后的 Part 完整保留
  keep_turns=0  压缩路径:无 tail 保留,全部进 head 截

设计见 mydocs/specs/2026-06-17-compaction-direction-5-6-7-design.md §2.E
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from agent_lg.transcript.parts import Part, ToolResult, UserText

_TRUNCATION_MARKER = "\n... [truncated, original {orig} chars]"


class PruneStats(BaseModel):
    """单次 prune 的统计信息。

    进 ReactState.prune_events reducer,走 langgraph 原生 msgpack 适配。
    """

    model_config = ConfigDict(frozen=True)

    original_part_count: int
    truncated_tool_messages: int
    chars_saved: int
    turns_kept_intact: int
    protected_tools_hit: list[str] = Field(default_factory=list)
    changed: bool = False


def prune_parts_for_llm(
    parts: list[Part],
    *,
    keep_turns: int,
    tool_output_max_chars: int,
    protected_tools: frozenset[str],
) -> tuple[list[Part], PruneStats]:
    """裁剪 Part 列表给 LLM 看。原列表不动,返回新列表 + 统计。"""
    if not parts:
        return [], PruneStats(
            original_part_count=0,
            truncated_tool_messages=0,
            chars_saved=0,
            turns_kept_intact=0,
            protected_tools_hit=[],
            changed=False,
        )

    user_indices = [i for i, p in enumerate(parts) if isinstance(p, UserText)]

    if keep_turns == 0:
        tail_start = len(parts)
    elif len(user_indices) <= keep_turns:
        return list(parts), PruneStats(
            original_part_count=len(parts),
            truncated_tool_messages=0,
            chars_saved=0,
            turns_kept_intact=len(user_indices),
            protected_tools_hit=[],
            changed=False,
        )
    else:
        tail_start = user_indices[-keep_turns]

    head = parts[:tail_start]
    tail = parts[tail_start:]

    new_head: list[Part] = []
    truncated_count = 0
    chars_saved = 0
    protected_hit: list[str] = []

    for p in head:
        if not isinstance(p, ToolResult):
            new_head.append(p)
            continue
        if p.tool_name in protected_tools:
            new_head.append(p)
            protected_hit.append(p.tool_name)
            continue
        if len(p.content) <= tool_output_max_chars:
            new_head.append(p)
            continue
        marker = _TRUNCATION_MARKER.format(orig=len(p.content))
        truncated_content = p.content[:tool_output_max_chars] + marker
        new_head.append(p.model_copy(update={"content": truncated_content}))
        truncated_count += 1
        chars_saved += len(p.content) - len(truncated_content)

    return new_head + list(tail), PruneStats(
        original_part_count=len(parts),
        truncated_tool_messages=truncated_count,
        chars_saved=chars_saved,
        turns_kept_intact=keep_turns,
        protected_tools_hit=protected_hit,
        changed=truncated_count > 0,
    )
