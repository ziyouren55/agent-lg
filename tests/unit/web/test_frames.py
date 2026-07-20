"""帧协议 pydantic 模型：JSON round-trip + 判别联合解析。"""

from __future__ import annotations

import pydantic
import pytest

from agent_lg.web.frames import (
    AnswerDeltaFrame,
    AnswerEndFrame,
    CancelledFrame,
    CompactFrame,
    DoneFrame,
    ErrorFrame,
    ExtensionGrantedFrame,
    Frame,
    RecursionLimitFrame,
    SubagentFrame,
    ThinkingFrame,
    ToolCallFrame,
    ToolResultFrame,
    UserFrame,
)


def test_answer_delta_frame_json_roundtrip() -> None:
    f = AnswerDeltaFrame(session_id="s1", seq=3, text="hel")
    dumped = f.model_dump_json()
    parsed = AnswerDeltaFrame.model_validate_json(dumped)
    assert parsed.type == "answer_delta"
    assert parsed.text == "hel"
    assert parsed.session_id == "s1"
    assert parsed.seq == 3


def test_tool_call_frame_carries_tool_call_id() -> None:
    f = ToolCallFrame(
        session_id="s1", seq=1, tool_call_id="call_abc", name="read_file",
        summary="read_file(path=x)",
    )
    assert f.tool_call_id == "call_abc"
    assert f.type == "tool_call"


def test_subagent_frame_optional_fields_default_none() -> None:
    f = SubagentFrame(
        session_id="s1", seq=2, phase="start", agent_name="researcher",
        task_id="t1",
    )
    assert f.parent_tool_call_id is None
    assert f.steps is None
    assert f.duration is None


def test_done_frame_only_header() -> None:
    f = DoneFrame(session_id="s1", seq=9)
    assert f.type == "done"
    d = f.model_dump()
    assert set(d) == {"type", "session_id", "seq"}


def test_error_frame_fields() -> None:
    f = ErrorFrame(session_id="s1", seq=0, error_type="ValueError", message="boom")
    assert f.error_type == "ValueError"


def test_frame_discriminated_union_parses_by_type() -> None:
    """Frame 联合类型能按 type 判别键把任意帧 JSON 解回正确子类。"""
    adapter = pydantic.TypeAdapter(Frame)
    raw = '{"type":"tool_result","session_id":"s1","seq":4,"tool_call_id":"c","name":"n","content":"ok","status":"ok"}'
    parsed = adapter.validate_json(raw)
    assert isinstance(parsed, ToolResultFrame)
    assert parsed.status == "ok"


def test_frame_rejects_unknown_type() -> None:
    adapter = pydantic.TypeAdapter(Frame)
    with pytest.raises(pydantic.ValidationError):
        adapter.validate_json('{"type":"bogus","session_id":"s","seq":0}')


@pytest.mark.parametrize(
    "cls,kwargs",
    [
        (ThinkingFrame, {"text": None, "n_chars": 42}),
        (AnswerEndFrame, {"markdown": "# hi"}),
        (CompactFrame, {"tokens_before": 100, "tokens_after": 40, "noop": False, "breaker_tripped": False}),
        (ExtensionGrantedFrame, {"grant_no": 1, "grants_total": 3, "new_limit": 40, "step": 20, "hard_ceiling": 100}),
        (RecursionLimitFrame, {"content": "hit", "reason": "grants_exhausted", "step": 40}),
        (CancelledFrame, {"reason": "user"}),
    ],
)
def test_all_frames_json_serializable(cls, kwargs) -> None:
    """约束：每帧必须 JSON 可序列化（不含 LangChain 对象）。"""
    f = cls(session_id="s1", seq=0, **kwargs)
    s = f.model_dump_json()
    assert isinstance(s, str) and len(s) > 0


def test_user_frame_roundtrip() -> None:
    """UserFrame 历史回放帧 JSON round-trip。"""
    f = UserFrame(session_id="s1", seq=0, text="hi")
    assert UserFrame.model_validate_json(f.model_dump_json()).text == "hi"


def test_permission_asked_frame_roundtrip() -> None:
    from pydantic import TypeAdapter

    from agent_lg.web.frames import PermissionAskedFrame

    f = PermissionAskedFrame(
        session_id="s1", seq=3, request_id="ab12cd34",
        tool_name="run_shell", args_summary="rm -rf /tmp/x",
        reason="敏感命令", options=["once", "session", "deny"],
    )
    dumped = f.model_dump_json()
    back = TypeAdapter(Frame).validate_json(dumped)
    assert isinstance(back, PermissionAskedFrame)
    assert back.type == "permission_asked"
    assert back.request_id == "ab12cd34"
    assert back.options == ["once", "session", "deny"]
