"""Part 序列 → 历史帧投影（§3.4 决策 A）。"""

from __future__ import annotations

from agent_lg.transcript.parts import (
    AssistantText,
    StepStart,
    ToolCall,
    ToolResult,
    TurnEnd,
    UserText,
)
from agent_lg.web.frames import (
    AnswerEndFrame,
    ToolCallFrame,
    ToolResultFrame,
    UserFrame,
)
from agent_lg.web.history import project_history


def test_user_and_assistant_text_projected() -> None:
    parts = [UserText(content="q"), AssistantText(content="a")]
    frames = project_history(parts, session_id="s1")
    assert isinstance(frames[0], UserFrame)
    assert frames[0].text == "q"
    assert isinstance(frames[1], AnswerEndFrame)
    assert frames[1].markdown == "a"


def test_tool_call_and_result_projected() -> None:
    parts = [
        ToolCall(tool_call_id="c1", tool_name="read_file", args={"path": "x"}),
        ToolResult(tool_call_id="c1", tool_name="read_file", content="data", status="ok"),
    ]
    frames = project_history(parts, session_id="s1")
    assert isinstance(frames[0], ToolCallFrame)
    assert frames[0].tool_call_id == "c1"
    assert isinstance(frames[1], ToolResultFrame)
    assert frames[1].status == "ok"


def test_structural_parts_skipped() -> None:
    parts = [StepStart(), TurnEnd(reason="normal"), UserText(content="hi")]
    frames = project_history(parts, session_id="s1")
    # 只 UserText 产帧
    assert len(frames) == 1
    assert frames[0].type == "user"


def test_seq_monotonic() -> None:
    parts = [UserText(content="a"), AssistantText(content="b")]
    frames = project_history(parts, session_id="s1")
    assert [f.seq for f in frames] == [0, 1]
