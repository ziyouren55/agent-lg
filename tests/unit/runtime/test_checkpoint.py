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


def test_all_part_types_are_in_msgpack_allowlist() -> None:
    """Part 联合里每个成员都必须在 ALLOWED_MSGPACK_TYPES 白名单里。

    动态从 Part 联合派生成员(不手写清单)——这样加新 Part 类型时若忘了同步
    白名单,本测自动挂,不会像手写清单那样连测试一起漏。
    历史 bug: FilePart 曾漏进白名单,跨 turn checkpoint 反序列化退化成 dict。
    """
    from typing import get_args
    from agent_lg.transcript import Part

    part_members = set(get_args(Part))
    allowlist_set = set(ALLOWED_MSGPACK_TYPES)
    missing = part_members - allowlist_set
    assert not missing, (
        f"Part 类型 {missing} 没在 runtime.checkpoint.ALLOWED_MSGPACK_TYPES 里——"
        f"加新 Part 类型必须同步白名单,否则跨轮 checkpoint 反序列化默默退化成 dict。"
    )
