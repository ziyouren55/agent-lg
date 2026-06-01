"""字数估算：覆盖各 Part 类型，跳过 Step* 和 Compaction 自身。"""
from __future__ import annotations

from agent_lg.compaction.estimate import estimate_chars
from agent_lg.transcript import (
    AssistantText,
    Compaction,
    ToolCall,
    ToolResult,
    UserText,
)
from agent_lg.transcript.parts import StepFinish, StepStart


def test_empty_returns_zero() -> None:
    assert estimate_chars([]) == 0


def test_user_text_counts_content() -> None:
    assert estimate_chars([UserText(content="abc")]) == 3


def test_assistant_text_counts_content() -> None:
    assert estimate_chars([AssistantText(content="hello")]) == 5


def test_step_parts_are_skipped() -> None:
    assert estimate_chars([StepStart(), StepFinish()]) == 0


def test_compaction_self_skipped() -> None:
    """Compaction 自身只是个指针，没文本贡献。"""
    assert estimate_chars([Compaction(tail_start_id="x")]) == 0


def test_tool_call_counts_name_and_args() -> None:
    n = estimate_chars([ToolCall(tool_call_id="1", tool_name="read_file", args={"path": "a"})])
    assert n == len("read_file") + len('{"path": "a"}')


def test_tool_call_empty_args() -> None:
    n = estimate_chars([ToolCall(tool_call_id="1", tool_name="x", args={})])
    assert n == len("x") + len("{}")


def test_tool_result_counts_content() -> None:
    n = estimate_chars([
        ToolResult(tool_call_id="1", tool_name="r", content="hello world", status="ok")
    ])
    assert n == len("hello world")


def test_combined() -> None:
    """混合场景：粗略加和。"""
    n = estimate_chars([
        UserText(content="aaa"),
        AssistantText(content="bbbb"),
        StepStart(),
        ToolCall(tool_call_id="1", tool_name="x", args={}),
        StepFinish(),
    ])
    assert n >= 3 + 4 + 1  # name "x" 至少 1
