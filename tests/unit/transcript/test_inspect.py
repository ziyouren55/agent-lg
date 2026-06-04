from agent_lg.transcript import (
    AssistantText,
    StepFinish,
    StepStart,
    ToolCall,
    ToolResult,
    Transcript,
    UserText,
)


def _tc(tcid: str, name: str = "grep") -> ToolCall:
    return ToolCall(tool_call_id=tcid, tool_name=name, args={})


def _tr(tcid: str, name: str = "grep", status: str = "ok") -> ToolResult:
    return ToolResult(tool_call_id=tcid, tool_name=name, content="", status=status)


class TestFindOrphanToolCalls:
    def test_empty_transcript(self):
        assert Transcript.from_parts([]).orphan_tool_calls() == []

    def test_no_tool_calls(self):
        transcript = [
            UserText(content="hi"),
            AssistantText(content="hello"),
            StepStart(),
            StepFinish(),
        ]
        assert Transcript.from_parts(transcript).orphan_tool_calls() == []

    def test_all_paired(self):
        tc1 = _tc("a")
        tc2 = _tc("b")
        transcript = [
            UserText(content="hi"),
            tc1,
            _tr("a"),
            tc2,
            _tr("b"),
        ]
        assert Transcript.from_parts(transcript).orphan_tool_calls() == []

    def test_single_orphan(self):
        tc1 = _tc("a")
        transcript = [
            UserText(content="hi"),
            AssistantText(content="thinking"),
            tc1,
        ]
        assert Transcript.from_parts(transcript).orphan_tool_calls() == [tc1]

    def test_multiple_orphans(self):
        tc1 = _tc("a")
        tc2 = _tc("b")
        tc3 = _tc("c")
        transcript = [
            UserText(content="hi"),
            tc1,
            tc2,
            tc3,
        ]
        assert Transcript.from_parts(transcript).orphan_tool_calls() == [tc1, tc2, tc3]

    def test_partial_pairing_across_steps(self):
        tc_paired = _tc("paired")
        tc_orphan_1 = _tc("orphan1")
        tc_orphan_2 = _tc("orphan2")
        tc_paired_2 = _tc("paired2")
        transcript = [
            StepStart(),
            UserText(content="hi"),
            AssistantText(content="step 1 thinking"),
            tc_paired,
            _tr("paired"),
            StepFinish(),
            StepStart(),
            AssistantText(content="step 2 thinking"),
            tc_orphan_1,
            tc_paired_2,
            _tr("paired2"),
            tc_orphan_2,
            StepFinish(reason="recursion_limit"),
        ]
        assert Transcript.from_parts(transcript).orphan_tool_calls() == [tc_orphan_1, tc_orphan_2]

    def test_returns_in_transcript_order_not_reverse(self):
        tc_first = _tc("first")
        tc_second = _tc("second")
        tc_third = _tc("third")
        transcript = [
            tc_first,
            tc_second,
            tc_third,
        ]
        result = Transcript.from_parts(transcript).orphan_tool_calls()
        assert [p.tool_call_id for p in result] == ["first", "second", "third"]

    def test_orphan_with_tool_result_for_other_id(self):
        tc1 = _tc("a")
        transcript = [
            tc1,
            _tr("z"),
        ]
        assert Transcript.from_parts(transcript).orphan_tool_calls() == [tc1]

    def test_tool_result_before_call_does_not_count_as_pair(self):
        tc1 = _tc("a")
        transcript = [
            _tr("a"),
            tc1,
        ]
        assert Transcript.from_parts(transcript).orphan_tool_calls() == [tc1]
