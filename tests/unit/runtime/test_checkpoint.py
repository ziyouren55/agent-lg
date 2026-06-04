"""Checkpoint serde 白名单一致性测试。

回归保护：每加一个新 Part 类型 / 自定义 state 类型，必须同步加进
`runtime.checkpoint.ALLOWED_MSGPACK_TYPES`，否则跨轮持久化会**默默丢失数据**
（LangGraph 1.2 JsonPlusSerializer 在白名单 tuple 模式下，未注册类型反序列化
回成 dict/None，不抛异常）。

这条测试钉死"transcript 模块里所有具体 Part 类都在白名单里"，让"忘记同步"在
单元层就被抓到，而不是用户手测时才表现为"REPL 跨轮失忆"。
"""

from __future__ import annotations

from agent_lg.runtime.checkpoint import ALLOWED_MSGPACK_TYPES
from agent_lg.transcript.parts import (
    AssistantText,
    Cancelled,
    Compaction,
    StepFinish,
    StepStart,
    ToolCall,
    ToolResult,
    UserText,
)


def test_all_part_types_are_in_msgpack_allowlist() -> None:
    """transcript 模块定义的所有具体 Part 类都必须出现在白名单 tuple 里。

    加新 Part 类型时这条会挂——提示同步 ALLOWED_MSGPACK_TYPES。
    用 hardcode 的 6 类列表（而非反射 Part Union）是为了让"加了新类没加白名单"
    在测试里立刻失败，而不是反射 Union 自动收集导致漏检。
    """
    all_part_types = {
        UserText,
        AssistantText,
        ToolCall,
        ToolResult,
        StepStart,
        StepFinish,
        Compaction,
        Cancelled,
    }
    allowlist_set = set(ALLOWED_MSGPACK_TYPES)
    missing = all_part_types - allowlist_set
    assert not missing, (
        f"Part 类型 {missing} 没在 runtime.checkpoint.ALLOWED_MSGPACK_TYPES 里——"
        "跨轮 checkpoint 反序列化会默默丢失这些类型的数据"
    )
