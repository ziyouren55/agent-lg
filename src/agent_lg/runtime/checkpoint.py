"""Checkpointer serde 配置：单一来源，REPL 与测试共用。

为什么抽这层：LangGraph 1.2 的 JsonPlusSerializer 在
`allowed_msgpack_modules=tuple(...)` 模式下，对不在白名单里的自定义 pydantic
类型反序列化时**会默默回成 dict 或 None**（不抛异常），第二轮 checkpoint 加载
回来时数据静默丢失。具体表现是 REPL 跨轮失忆——LLM 看不到上一轮 transcript。

每加一个新的 Part 类型 / 自定义 state 字段类型，都必须把它加进这里——否则跨轮
持久化默默坏掉。把 serde 配置和它的回归测试钉在一起，让"忘记加白名单"在 CI
就被抓住而不是上线后用户撞到。
"""

from __future__ import annotations

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from agent_lg.context.prune import PruneStats
from agent_lg.transcript import (
    AssistantText,
    Cancelled,
    Compaction,
    FilePart,
    StepStart,
    ToolCall,
    ToolResult,
    TurnEnd,
    UserText,
)

# 所有需要在 checkpoint 里 round-trip 的自定义 pydantic 类型。
# 加新类型时改这里 + 给 tests/integration/runtime/test_checkpoint_serde_round_trip.py
# 加对应的 round-trip 断言。
ALLOWED_MSGPACK_TYPES: tuple[type, ...] = (
    PruneStats,
    UserText,
    AssistantText,
    Compaction,
    ToolCall,
    ToolResult,
    StepStart,
    TurnEnd,
    Cancelled,
    FilePart,
)


def make_repl_serde() -> JsonPlusSerializer:
    """造 REPL InMemorySaver 用的 serde。

    必须传 tuple 形式的 allowed_msgpack_modules——permissive(True) 模式下
    with_msgpack_allowlist() 是 no-op，会回到不带白名单的默认行为，并对每个
    自定义类型刷 "Deserializing unregistered type" 警告。
    """
    return JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_MSGPACK_TYPES)
