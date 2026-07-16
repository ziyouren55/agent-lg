"""initial_react_state 行为等价守护:重构后字段值与手写基线逐字段相等。

注: brief 里的 FilePart 在本 codebase 中不存在(transcript/parts.py 无此类型),
故 test_initial_state_appends_attachments 用 UserText 作为 attachment 替代,
语义等价——测的是 attachments 追加逻辑,而非 Part 子类型。
"""
from __future__ import annotations

from agent_lg.graphs.state import initial_react_state
from agent_lg.transcript import UserText


def test_initial_state_fields_match_baseline():
    """non-transcript 字段等于历史基线值(重构不改行为)。"""
    st = initial_react_state("hello")
    assert st["reflection_count"] == 0
    assert st["reflection_events"] == []
    assert st["prune_events"] == []
    assert st["compact_events"] == []
    assert st["last_input_tokens"] == 0
    assert st["compact_failure_streak"] == 0


def test_initial_state_transcript_is_usertext():
    """transcript 首元素是 UserText(user_input),无 attachments 时长度 1。"""
    st = initial_react_state("hello")
    assert len(st["transcript"]) == 1
    assert isinstance(st["transcript"][0], UserText)
    assert st["transcript"][0].content == "hello"


def test_initial_state_appends_attachments():
    """有 attachments 时追加在 UserText 之后(逐字等价原行为)。

    FilePart 在本 codebase 中不存在,用 UserText 作为 Part 替代,
    不影响测试目的:验证 attachments 追加语义。

    注: UserText 含 uuid/timestamp default_factory,不能跨构造比 ==;
    故断言 transcript[0] 是首 UserText、transcript[1] 是同一 extra 对象。
    """
    extra = UserText(content="attachment-placeholder")
    st = initial_react_state("look", attachments=[extra])
    assert len(st["transcript"]) == 2
    assert isinstance(st["transcript"][0], UserText)
    assert st["transcript"][0].content == "look"
    assert st["transcript"][1] is extra
