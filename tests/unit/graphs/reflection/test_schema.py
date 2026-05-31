"""ReflectionVerdict / ReflectionEvent schema 测试。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent_lg.graphs.reflection.schema import ReflectionEvent, ReflectionVerdict


def test_verdict_accepts_continue_and_force_finish() -> None:
    """schema 收窄后只剩 continue / force_finish 两个 action。"""
    v1 = ReflectionVerdict(
        judgment="on_track",
        reasoning="正常推进",
        suggested_action="continue",
    )
    v2 = ReflectionVerdict(
        judgment="should_finish",
        reasoning="任务已经做完了",
        suggested_action="force_finish",
        hint_message="基于现有信息已能给出答案",
    )
    assert v1.suggested_action == "continue"
    assert v2.suggested_action == "force_finish"
    assert v2.hint_message == "基于现有信息已能给出答案"


def test_verdict_hint_message_optional() -> None:
    v = ReflectionVerdict(
        judgment="on_track",
        reasoning="正常推进",
        suggested_action="continue",
    )
    assert v.hint_message is None


def test_verdict_rejects_unknown_judgment() -> None:
    with pytest.raises(ValidationError):
        ReflectionVerdict(
            judgment="weird",
            reasoning="x",
            suggested_action="continue",
        )


def test_verdict_rejects_unknown_action() -> None:
    with pytest.raises(ValidationError):
        ReflectionVerdict(
            judgment="stuck",
            reasoning="x",
            suggested_action="reboot",
        )


def test_verdict_rejects_inject_hint() -> None:
    """schema 收窄后 inject_hint 不再合法——避免 reflect mid-stream 写
    SystemMessage 污染主 chat transcript。LLM 万一仍输出 inject_hint
    会被 pydantic 拒，由 include_raw 兜底降级成 continue verdict。"""
    with pytest.raises(ValidationError):
        ReflectionVerdict(
            judgment="stuck",
            reasoning="连续两次工具失败",
            suggested_action="inject_hint",
            hint_message="换个工具试试",
        )


def test_event_is_typeddict_with_required_fields() -> None:
    """ReflectionEvent 是 TypedDict（runtime 即 dict），字段完整就行。
    event 的 suggested_action 是 str 不是 Literal，所以历史上的
    inject_hint 取值仍能存进事件流（用于 audit 老 checkpoint）。"""
    ev: ReflectionEvent = {
        "judgment": "stuck",
        "reasoning": "x",
        "suggested_action": "continue",
        "hint_message": None,
        "triggered_by": "consecutive_tool_failures",
    }
    assert ev["triggered_by"] == "consecutive_tool_failures"
    assert ev["suggested_action"] == "continue"
