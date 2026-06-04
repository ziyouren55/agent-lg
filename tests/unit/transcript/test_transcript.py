"""Transcript 类单测:构造 / delta / dunder / frozen + 读侧方法。

设计见 mydocs/specs/2026-06-04-transcript-view-class-design.md。
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent_lg.transcript import (
    AssistantText,
    Cancelled,
    Compaction,
    StepFinish,
    StepStart,
    ToolCall,
    ToolResult,
    Transcript,
    UserText,
)


# ===== Task 1:骨架 =====


class TestConstruction:
    def test_default_constructor_empty(self) -> None:
        t = Transcript()
        assert t.parts == []

    def test_from_parts_copies_into_list(self) -> None:
        u = UserText(content="hi")
        t = Transcript.from_parts([u])
        assert t.parts == [u]

    def test_from_parts_accepts_arbitrary_sequence(self) -> None:
        u = UserText(content="hi")
        t = Transcript.from_parts((u,))   # tuple 也可以
        assert t.parts == [u]

    def test_from_state_extracts_transcript_field(self) -> None:
        u = UserText(content="hi")
        state = {"transcript": [u], "reflection_count": 0}
        t = Transcript.from_state(state)  # type: ignore[arg-type]
        assert t.parts == [u]

    def test_from_state_handles_missing_field(self) -> None:
        t = Transcript.from_state({})  # type: ignore[arg-type]
        assert t.parts == []

    def test_from_state_handles_none_field(self) -> None:
        t = Transcript.from_state({"transcript": None})  # type: ignore[arg-type]
        assert t.parts == []


class TestDelta:
    def test_delta_wraps_parts_in_dict(self) -> None:
        c = Cancelled(reason="user_interrupt")
        a = AssistantText(content="ok")
        assert Transcript.delta(c, a) == {"transcript": [c, a]}

    def test_delta_empty_returns_empty_list(self) -> None:
        assert Transcript.delta() == {"transcript": []}


class TestDunder:
    def test_iter_yields_parts(self) -> None:
        u = UserText(content="hi")
        a = AssistantText(content="hello")
        t = Transcript.from_parts([u, a])
        assert list(t) == [u, a]

    def test_len_matches_parts(self) -> None:
        t = Transcript.from_parts([UserText(content="hi")])
        assert len(t) == 1

    def test_no_getitem(self) -> None:
        """故意不实现 __getitem__,避免被当 list 滥用。"""
        t = Transcript.from_parts([UserText(content="hi")])
        with pytest.raises(TypeError):
            _ = t[0]    # type: ignore[index]


class TestFrozen:
    def test_cannot_reassign_parts(self) -> None:
        t = Transcript.from_parts([UserText(content="hi")])
        with pytest.raises(FrozenInstanceError):
            t.parts = [UserText(content="other")]   # type: ignore[misc]


# ===== Task 3:读侧方法 =====


class TestOrphanToolCalls:
    def test_empty_transcript(self) -> None:
        assert Transcript().orphan_tool_calls() == []

    def test_paired_no_orphans(self) -> None:
        tc = ToolCall(tool_call_id="c1", tool_name="grep", args={})
        tr = ToolResult(tool_call_id="c1", tool_name="grep", content="r")
        t = Transcript.from_parts([tc, tr])
        assert t.orphan_tool_calls() == []

    def test_unpaired_returns_orphans(self) -> None:
        tc = ToolCall(tool_call_id="c1", tool_name="grep", args={})
        t = Transcript.from_parts([tc])
        assert t.orphan_tool_calls() == [tc]

    def test_preserves_order(self) -> None:
        tc1 = ToolCall(tool_call_id="c1", tool_name="g", args={})
        tc2 = ToolCall(tool_call_id="c2", tool_name="g", args={})
        tc3 = ToolCall(tool_call_id="c3", tool_name="g", args={})
        t = Transcript.from_parts([tc1, tc2, tc3])
        assert t.orphan_tool_calls() == [tc1, tc2, tc3]


class TestToMessages:
    def test_empty(self) -> None:
        assert Transcript().to_messages() == []

    def test_user_text_to_human(self) -> None:
        out = Transcript.from_parts([UserText(content="hi")]).to_messages()
        assert len(out) == 1
        assert isinstance(out[0], HumanMessage)
        assert out[0].content == "hi"

    def test_assistant_with_tool_calls(self) -> None:
        tc = ToolCall(tool_call_id="c1", tool_name="grep", args={"q": "x"})
        out = Transcript.from_parts([
            AssistantText(content="will search"),
            tc,
        ]).to_messages()
        assert len(out) == 1
        assert isinstance(out[0], AIMessage)
        assert out[0].content == "will search"
        assert out[0].tool_calls[0]["id"] == "c1"

    def test_step_markers_transparent(self) -> None:
        out = Transcript.from_parts([
            UserText(content="q"),
            StepStart(),
            AssistantText(content="a"),
            StepFinish(reason="normal"),
        ]).to_messages()
        # StepStart/StepFinish 不出消息
        assert len(out) == 2

    def test_tool_result_to_tool_message(self) -> None:
        out = Transcript.from_parts([
            ToolResult(tool_call_id="c1", tool_name="grep", content="r"),
        ]).to_messages()
        assert len(out) == 1
        assert isinstance(out[0], ToolMessage)
        assert out[0].tool_call_id == "c1"

    def test_cancelled_to_system_message(self) -> None:
        out = Transcript.from_parts([
            Cancelled(reason="user_interrupt"),
        ]).to_messages()
        assert len(out) == 1
        assert isinstance(out[0], SystemMessage)
        assert "中止" in str(out[0].content)


class TestFilterCompacted:
    def test_no_compaction_returns_self_parts(self) -> None:
        u = UserText(content="hi")
        t = Transcript.from_parts([u])
        out = t.filter_compacted()
        assert isinstance(out, Transcript)
        assert out.parts == [u]

    def test_compaction_keeps_summary_and_tail(self) -> None:
        summary = AssistantText(content="summary", metadata={"is_summary": True})
        old_user = UserText(content="old")
        new_user = UserText(content="new")
        comp = Compaction(tail_start_id=new_user.id)
        t = Transcript.from_parts([summary, old_user, comp, new_user])
        out = t.filter_compacted()
        # summary + new_user(old_user 在 anchor 之前被裁)
        assert out.parts == [summary, new_user]


class TestDeriveForLlm:
    def test_combines_filter_and_to_messages(self) -> None:
        out = Transcript.from_parts([
            UserText(content="q"),
            AssistantText(content="a"),
        ]).derive_for_llm()
        assert len(out) == 2
        assert isinstance(out[0], HumanMessage)
        assert isinstance(out[1], AIMessage)


class TestDeriveForReflect:
    def test_currently_alias_of_derive_for_llm(self) -> None:
        parts = [UserText(content="q"), AssistantText(content="a")]
        t = Transcript.from_parts(parts)
        assert t.derive_for_reflect() == t.derive_for_llm()
