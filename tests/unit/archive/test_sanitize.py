"""sanitize_transcript 单元测试。

对齐 spec §2.1 / §5.1。sanitize 是纯函数,不做 I/O,只扫尾部孤儿 ToolCall
追 synthetic ToolResult(cancelled)。
"""
from __future__ import annotations

from agent_lg.archive.sanitize import (
    _RESUME_CANCELLED_CONTENT,
    sanitize_transcript,
)
from agent_lg.transcript import (
    AssistantText,
    ToolCall,
    ToolResult,
    UserText,
)


def test_empty_transcript_returns_empty() -> None:
    """空 transcript → (空, 空),不炸。"""
    full, appended = sanitize_transcript([])
    assert full == []
    assert appended == []


def test_no_orphan_returns_original() -> None:
    """所有 ToolCall 都配对 → full = 原 list,appended = []。"""
    parts = [
        UserText(content="hello"),
        AssistantText(content="hi"),
    ]
    full, appended = sanitize_transcript(parts)
    assert full == parts
    assert appended == []


def test_single_orphan_gets_synthetic() -> None:
    """末尾单个 ToolCall 未配对 → 补 1 条 ToolResult(cancelled)。"""
    call = ToolCall(tool_call_id="c1", tool_name="read_file", args={"path": "x"})
    parts = [UserText(content="q"), AssistantText(content="thinking"), call]

    full, appended = sanitize_transcript(parts)

    assert len(appended) == 1
    synth = appended[0]
    assert isinstance(synth, ToolResult)
    assert synth.tool_call_id == "c1"
    assert synth.tool_name == "read_file"
    assert synth.status == "cancelled"
    assert synth.content == _RESUME_CANCELLED_CONTENT
    assert full == parts + [synth]


def test_multiple_orphans_all_get_synthetic() -> None:
    """两个平行未配对 ToolCall → 各补一条 synthetic。"""
    c1 = ToolCall(tool_call_id="c1", tool_name="read_file", args={"path": "a"})
    c2 = ToolCall(tool_call_id="c2", tool_name="glob_search", args={"pattern": "*.py"})
    parts = [UserText(content="q"), c1, c2]

    full, appended = sanitize_transcript(parts)

    assert len(appended) == 2
    assert {p.tool_call_id for p in appended} == {"c1", "c2"}
    assert all(p.status == "cancelled" for p in appended)
    assert full[-2:] == appended


def test_only_orphan_at_tail_gets_synthetic() -> None:
    """已配对的 ToolCall 不重复补 —— 只补真正孤儿的。"""
    c1 = ToolCall(tool_call_id="c1", tool_name="read_file", args={"path": "a"})
    r1 = ToolResult(tool_call_id="c1", tool_name="read_file", content="ok", status="ok")
    c2 = ToolCall(tool_call_id="c2", tool_name="write_file", args={"path": "b"})
    parts = [UserText(content="q"), c1, r1, AssistantText(content="next"), c2]

    full, appended = sanitize_transcript(parts)

    assert len(appended) == 1
    assert appended[0].tool_call_id == "c2"
    assert full == parts + appended
