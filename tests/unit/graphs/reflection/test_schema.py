"""ReflectionVerdict / ReflectionEvent schema 测试。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent_lg.graphs.reflection.schema import ReflectionEvent, ReflectionVerdict


def test_verdict_accepts_valid_judgment_and_action() -> None:
    v = ReflectionVerdict(
        judgment="stuck",
        reasoning="连续两次工具失败",
        suggested_action="inject_hint",
        hint_message="换个工具试试",
    )
    assert v.judgment == "stuck"
    assert v.suggested_action == "inject_hint"
    assert v.hint_message == "换个工具试试"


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


def test_event_is_typeddict_with_required_fields() -> None:
    ev: ReflectionEvent = {
        "judgment": "stuck",
        "reasoning": "x",
        "suggested_action": "inject_hint",
        "hint_message": "y",
        "triggered_by": "consecutive_tool_failures",
    }
    assert ev["triggered_by"] == "consecutive_tool_failures"
    assert ev["hint_message"] == "y"
