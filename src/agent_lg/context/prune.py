"""Turn 级别的 ToolMessage 截断 prune。纯函数，无副作用。

算法：
1. 找所有 HumanMessage 的索引；不足 keep_turns 个 → 原样返回
2. tail_start = user_indices[-keep_turns]：最近 keep_turns 个 user turn 起点
3. head = messages[:tail_start]，tail = messages[tail_start:]
4. 对 head 里的非保护 ToolMessage 按 tool_output_max_chars 截断 content；
   保护名单（默认 task_write）整条不动；非 ToolMessage 原样保留
5. 返回 head + tail 与 PruneStats

设计见 mydocs/specs/2026-05-31-prune-context-design.md。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage


@dataclass(frozen=True)
class PruneStats:
    """单次 prune 的统计信息。给 /debug 渲染 + 未来日志用。"""

    original_message_count: int
    truncated_tool_messages: int
    chars_saved: int
    turns_kept_intact: int
    protected_tools_hit: tuple[str, ...] = field(default_factory=tuple)
    changed: bool = False


def prune_for_llm(
    messages: list[BaseMessage],
    *,
    keep_turns: int = 2,
    tool_output_max_chars: int = 2000,
    protected_tools: frozenset[str] = frozenset({"task_write"}),
) -> tuple[list[BaseMessage], PruneStats]:
    """裁剪 messages 给 LLM 看。返回 (新列表, 统计)。原列表不动。"""
    raise NotImplementedError
