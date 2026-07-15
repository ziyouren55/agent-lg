from datetime import datetime

import pytest
from pydantic import ValidationError

from agent_lg.transcript import (
    AssistantText,
    Cancelled,
    Part,
    TurnEnd,
    StepStart,
    ToolCall,
    ToolResult,
    UserText,
)
from agent_lg.transcript.parts import Compaction, FilePart


class TestUserText:
    def test_instantiate_with_content(self):
        part = UserText(content="hello")
        assert part.content == "hello"
        assert part.type == "user_text"

    def test_type_discriminator_default(self):
        assert UserText(content="x").type == "user_text"

    def test_frozen(self):
        part = UserText(content="hi")
        with pytest.raises(ValidationError):
            part.content = "changed"

    def test_id_auto_generated_unique(self):
        a = UserText(content="x")
        b = UserText(content="x")
        assert a.id != b.id
        assert isinstance(a.id, str)

    def test_timestamp_auto_generated(self):
        part = UserText(content="x")
        assert isinstance(part.timestamp, datetime)


class TestAssistantText:
    def test_instantiate(self):
        part = AssistantText(content="reply")
        assert part.content == "reply"
        assert part.type == "assistant_text"

    def test_frozen(self):
        part = AssistantText(content="x")
        with pytest.raises(ValidationError):
            part.content = "y"

    def test_id_unique_and_timestamp(self):
        a = AssistantText(content="x")
        b = AssistantText(content="x")
        assert a.id != b.id
        assert isinstance(a.timestamp, datetime)


class TestToolCall:
    def test_instantiate(self):
        part = ToolCall(tool_call_id="tc1", tool_name="grep", args={"pattern": "x"})
        assert part.tool_call_id == "tc1"
        assert part.tool_name == "grep"
        assert part.args == {"pattern": "x"}
        assert part.type == "tool_call"

    def test_frozen(self):
        part = ToolCall(tool_call_id="tc1", tool_name="grep", args={})
        with pytest.raises(ValidationError):
            part.tool_name = "other"

    def test_id_unique_and_timestamp(self):
        a = ToolCall(tool_call_id="tc1", tool_name="x", args={})
        b = ToolCall(tool_call_id="tc2", tool_name="x", args={})
        assert a.id != b.id
        assert isinstance(a.timestamp, datetime)


class TestToolResult:
    def test_instantiate_default_status(self):
        part = ToolResult(tool_call_id="tc1", tool_name="grep", content="match")
        assert part.status == "ok"
        assert part.type == "tool_result"

    def test_instantiate_explicit_status(self):
        part = ToolResult(
            tool_call_id="tc1",
            tool_name="grep",
            content="boom",
            status="error",
        )
        assert part.status == "error"

    def test_status_cancelled(self):
        part = ToolResult(
            tool_call_id="tc1",
            tool_name="grep",
            content="cancel",
            status="cancelled",
        )
        assert part.status == "cancelled"

    def test_invalid_status_rejected(self):
        with pytest.raises(ValidationError):
            ToolResult(
                tool_call_id="tc1",
                tool_name="grep",
                content="",
                status="weird",
            )

    def test_frozen(self):
        part = ToolResult(tool_call_id="tc1", tool_name="grep", content="x")
        with pytest.raises(ValidationError):
            part.content = "y"

    def test_id_unique_and_timestamp(self):
        a = ToolResult(tool_call_id="tc1", tool_name="x", content="")
        b = ToolResult(tool_call_id="tc2", tool_name="x", content="")
        assert a.id != b.id
        assert isinstance(a.timestamp, datetime)


class TestStepStart:
    def test_instantiate(self):
        part = StepStart()
        assert part.type == "step_start"

    def test_frozen(self):
        part = StepStart()
        with pytest.raises(ValidationError):
            part.type = "user_text"

    def test_id_unique_and_timestamp(self):
        a = StepStart()
        b = StepStart()
        assert a.id != b.id
        assert isinstance(a.timestamp, datetime)


class TestTurnEnd:
    def test_instantiate_default_reason(self):
        part = TurnEnd()
        assert part.reason == "normal"
        assert part.type == "turn_end"

    def test_instantiate_explicit_reason(self):
        part = TurnEnd(reason="recursion_limit")
        assert part.reason == "recursion_limit"

    def test_reason_interrupted(self):
        part = TurnEnd(reason="interrupted")
        assert part.reason == "interrupted"

    def test_invalid_reason_rejected(self):
        with pytest.raises(ValidationError):
            TurnEnd(reason="exploded")

    def test_frozen(self):
        part = TurnEnd()
        with pytest.raises(ValidationError):
            part.reason = "interrupted"

    def test_id_unique_and_timestamp(self):
        a = TurnEnd()
        b = TurnEnd()
        assert a.id != b.id
        assert isinstance(a.timestamp, datetime)


class TestPartUnion:
    def test_union_includes_all_part_types(self):
        parts: list[Part] = [
            UserText(content="x"),
            AssistantText(content="x"),
            ToolCall(tool_call_id="tc1", tool_name="x", args={}),
            ToolResult(tool_call_id="tc1", tool_name="x", content=""),
            StepStart(),
            TurnEnd(),
            Compaction(tail_start_id="x"),
            Cancelled(reason="user_interrupt"),
        ]
        types = {p.type for p in parts}
        assert types == {
            "user_text",
            "assistant_text",
            "tool_call",
            "tool_result",
            "step_start",
            "turn_end",
            "compaction",
            "cancelled",
        }


def test_compaction_part_has_required_fields() -> None:
    c = Compaction(tail_start_id="abc-123")
    assert c.type == "compaction"
    assert c.tail_start_id == "abc-123"
    assert c.trigger == "auto"  # 默认 auto


def test_compaction_part_trigger_manual() -> None:
    c = Compaction(tail_start_id="x", trigger="manual")
    assert c.trigger == "manual"


def test_compaction_is_frozen() -> None:
    c = Compaction(tail_start_id="x")
    with pytest.raises(ValidationError):
        c.tail_start_id = "y"  # type: ignore[misc]


def test_compaction_has_id_and_timestamp() -> None:
    c = Compaction(tail_start_id="x")
    assert c.id  # 自动生成
    assert c.timestamp is not None


def test_assistant_text_metadata_defaults_empty() -> None:
    a = AssistantText(content="hi")
    assert a.metadata == {}


def test_assistant_text_metadata_accepts_is_summary() -> None:
    a = AssistantText(content="summary text", metadata={"is_summary": True})
    assert a.metadata["is_summary"] is True


def test_assistant_text_existing_callsites_not_broken() -> None:
    """没传 metadata 的旧调用方仍然能造对象。"""
    a = AssistantText(content="x")
    assert isinstance(a.metadata, dict)


def test_cancelled_part_schema():
    p = Cancelled(reason="user_interrupt")
    assert p.type == "cancelled"
    assert p.reason == "user_interrupt"
    # frozen
    with pytest.raises(ValidationError):
        p.reason = "other"  # type: ignore[misc]


def test_cancelled_part_round_trip_json():
    p = Cancelled(reason="user_interrupt")
    s = p.model_dump_json()
    p2 = Cancelled.model_validate_json(s)
    assert p2.reason == "user_interrupt"
    assert p2.id == p.id


def test_turn_end_reason_supports_cancelled():
    sf = TurnEnd(reason="cancelled")
    assert sf.reason == "cancelled"


def test_tool_result_attachments_default_empty():
    tr = ToolResult(tool_call_id="c1", tool_name="read_media_file", content="ok")
    assert tr.attachments == []


def test_tool_result_carries_file_parts_round_trip():
    fp = FilePart(mime="image/png", ref="blob:abc", filename="x.png")
    tr = ToolResult(
        tool_call_id="c1", tool_name="read_media_file", content="ok", attachments=[fp]
    )
    # pydantic JSON round-trip preserves nested FilePart
    dumped = tr.model_dump_json()
    restored = ToolResult.model_validate_json(dumped)
    assert len(restored.attachments) == 1
    assert restored.attachments[0].ref == "blob:abc"
    assert restored.attachments[0].mime == "image/png"
