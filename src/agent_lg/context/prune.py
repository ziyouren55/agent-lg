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

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, ConfigDict, Field


class PruneStats(BaseModel):
    """单次 prune 的统计信息。给 /debug 渲染 + 未来日志用。

    用 pydantic BaseModel 而非 dataclass：要进 ReactState 的 prune_events
    reducer，会被 LangGraph checkpointer 序列化。BaseModel 走 langgraph 的
    原生 msgpack 适配，不会触发"未注册类型"警告（dataclass 走通用回退路径
    + warning）。
    """

    model_config = ConfigDict(frozen=True)

    original_message_count: int
    truncated_tool_messages: int
    chars_saved: int
    turns_kept_intact: int
    protected_tools_hit: list[str] = Field(default_factory=list)
    changed: bool = False


def prune_for_llm(
    messages: list[BaseMessage],
    *,
    keep_turns: int = 2,
    tool_output_max_chars: int = 2000,
    protected_tools: frozenset[str] = frozenset({"task_write"}),
) -> tuple[list[BaseMessage], PruneStats]:
    """裁剪 messages 给 LLM 看。返回 (新列表, 统计)。原列表不动。"""
    if not messages:
        return [], PruneStats(
            original_message_count=0,
            truncated_tool_messages=0,
            chars_saved=0,
            turns_kept_intact=0,
            protected_tools_hit=[],
            changed=False,
        )

    user_indices = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if len(user_indices) <= keep_turns:
        return list(messages), PruneStats(
            original_message_count=len(messages),
            truncated_tool_messages=0,
            chars_saved=0,
            turns_kept_intact=len(user_indices),
            protected_tools_hit=[],
            changed=False,
        )

    tail_start = user_indices[-keep_turns]
    head = messages[:tail_start]
    tail = messages[tail_start:]

    new_head: list[BaseMessage] = []
    truncated_count = 0
    chars_saved = 0
    protected_hit: list[str] = []

    for m in head:
        if not isinstance(m, ToolMessage):
            new_head.append(m)
            continue
        if m.name in protected_tools:
            new_head.append(m)
            protected_hit.append(m.name)
            continue
        content_str = m.content if isinstance(m.content, str) else str(m.content)
        if len(content_str) <= tool_output_max_chars:
            new_head.append(m)
            continue
        truncated_content = (
            content_str[:tool_output_max_chars]
            + f"\n... [truncated, original {len(content_str)} chars]"
        )
        new_head.append(
            ToolMessage(
                content=truncated_content,
                tool_call_id=m.tool_call_id,
                name=m.name,
                status=m.status,
            )
        )
        truncated_count += 1
        # 净节省：扣掉 truncation 标记本身的字符数
        chars_saved += len(content_str) - len(truncated_content)

    pruned = new_head + list(tail)
    return pruned, PruneStats(
        original_message_count=len(messages),
        truncated_tool_messages=truncated_count,
        chars_saved=chars_saved,
        turns_kept_intact=keep_turns,
        protected_tools_hit=protected_hit,
        changed=truncated_count > 0,
    )
