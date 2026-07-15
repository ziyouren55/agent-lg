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


def test_tool_result_with_attachments_survives_msgpack_round_trip() -> None:
    """ToolResult.attachments 里的嵌套 FilePart 经 msgpack serde 后不退化成 dict。

    历史 bug 教训（三处注册点）：Part 联合、archive reader、ALLOWED_MSGPACK_TYPES
    三处必须同步。ToolResult 和 FilePart 已在白名单，但嵌套字段的 round-trip
    必须专门守护——防止未来改动意外漏掉嵌套类型注册。
    """
    from agent_lg.runtime.checkpoint import make_repl_serde
    from agent_lg.transcript.parts import FilePart, ToolResult

    serde = make_repl_serde()
    fp = FilePart(mime="image/png", ref="blob:deadbeef", filename="shot.png")
    original = ToolResult(
        tool_call_id="c1", tool_name="read_media_file", content="ok", attachments=[fp]
    )

    type_tag, blob = serde.dumps_typed(original)
    restored = serde.loads_typed((type_tag, blob))

    assert isinstance(restored, ToolResult), (
        f"ToolResult 反序列化失败 -> {type(restored).__name__}"
    )
    assert len(restored.attachments) == 1, (
        f"attachments 数量不对: {restored.attachments!r}"
    )
    assert isinstance(restored.attachments[0], FilePart), (
        f"attachments[0] 退化成 {type(restored.attachments[0]).__name__}（不是 FilePart）——"
        f"检查 ALLOWED_MSGPACK_TYPES 是否包含 FilePart"
    )
    assert restored.attachments[0].ref == "blob:deadbeef"
    assert restored.attachments[0].mime == "image/png"
    assert restored.attachments[0].filename == "shot.png"
