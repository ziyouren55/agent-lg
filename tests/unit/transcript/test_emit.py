"""parts_from_ai_message 单测。

确认 LLM 回包到 Part 序列的拆解：
- 纯文本 reply → 单个 AssistantText
- 纯 tool_calls reply → 多个 ToolCall（无前导 AssistantText）
- 混合 reply → AssistantText + ToolCall*
- 空 reply → 空列表（不 raise，由上层决定语义）
- tool_call 字段（id / name / args）原样传递

part_from_tool_message 单测：
- ToolMessage(success) → ToolResult(status="ok")
- ToolMessage(error)   → ToolResult(status="error")
- ToolMessage 没显式 status（默认 success）→ "ok"
- ToolMessage content 为非 str（list/dict）→ str() 兜底
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage

from agent_lg.transcript import (
    AssistantText,
    ToolCall,
    ToolResult,
    part_from_tool_message,
    parts_from_ai_message,
)


def test_text_only_reply_yields_single_assistant_text() -> None:
    msg = AIMessage(content="hello")
    parts = parts_from_ai_message(msg)
    assert len(parts) == 1
    assert isinstance(parts[0], AssistantText)
    assert parts[0].content == "hello"


def test_tool_calls_only_yields_tool_call_parts_no_assistant_text() -> None:
    msg = AIMessage(
        content="",
        tool_calls=[
            {"id": "c1", "name": "read_file", "args": {"path": "/x"}, "type": "tool_call"},
        ],
    )
    parts = parts_from_ai_message(msg)
    assert len(parts) == 1
    assert isinstance(parts[0], ToolCall)
    assert parts[0].tool_call_id == "c1"
    assert parts[0].tool_name == "read_file"
    assert parts[0].args == {"path": "/x"}


def test_mixed_content_and_tool_calls_yields_text_then_calls() -> None:
    msg = AIMessage(
        content="thinking",
        tool_calls=[
            {"id": "c1", "name": "read_file", "args": {"path": "/a"}, "type": "tool_call"},
            {"id": "c2", "name": "write_file", "args": {"path": "/b", "data": "x"}, "type": "tool_call"},
        ],
    )
    parts = parts_from_ai_message(msg)
    assert len(parts) == 3
    assert isinstance(parts[0], AssistantText)
    assert parts[0].content == "thinking"
    assert isinstance(parts[1], ToolCall)
    assert parts[1].tool_call_id == "c1"
    assert parts[1].tool_name == "read_file"
    assert parts[1].args == {"path": "/a"}
    assert isinstance(parts[2], ToolCall)
    assert parts[2].tool_call_id == "c2"
    assert parts[2].tool_name == "write_file"
    assert parts[2].args == {"path": "/b", "data": "x"}


def test_empty_content_no_tool_calls_returns_empty_list() -> None:
    msg = AIMessage(content="", tool_calls=[])
    parts = parts_from_ai_message(msg)
    assert parts == []


def test_anthropic_list_blocks_content_extracted_as_text() -> None:
    """Anthropic 回 list-of-blocks (含 thinking + text) 时,通过 .text 属性抽出 text 部分。

    历史行为 (修复前):非 str content 一律按空串,丢失 LLM 文本回复。
    新行为 (LangChain msg.text):跨 provider 统一从 list 抽 text block 拼接,
    跳过 thinking / image_url / tool_use 等非文本 block。
    """
    msg = AIMessage(
        content=[{"type": "text", "text": "hello from claude"}],  # type: ignore[arg-type]
        tool_calls=[
            {"id": "c1", "name": "t", "args": {}, "type": "tool_call"},
        ],
    )
    parts = parts_from_ai_message(msg)
    # 修复后:AssistantText (text 内容抽出) + ToolCall
    assert len(parts) == 2
    assert isinstance(parts[0], AssistantText)
    assert parts[0].content == "hello from claude"
    assert isinstance(parts[1], ToolCall)


# ---------------------------------------------------------------------------
# part_from_tool_message
# ---------------------------------------------------------------------------


def test_tool_message_success_maps_to_ok() -> None:
    msg = ToolMessage(
        content="ok",
        tool_call_id="1",
        name="read_file",
        status="success",
    )
    part = part_from_tool_message(msg)
    assert isinstance(part, ToolResult)
    assert part.status == "ok"
    assert part.tool_call_id == "1"
    assert part.tool_name == "read_file"
    assert part.content == "ok"


def test_tool_message_error_maps_to_error() -> None:
    msg = ToolMessage(
        content="boom",
        tool_call_id="2",
        name="run_shell",
        status="error",
    )
    part = part_from_tool_message(msg)
    assert isinstance(part, ToolResult)
    assert part.status == "error"
    assert part.tool_call_id == "2"
    assert part.tool_name == "run_shell"
    assert part.content == "boom"


def test_tool_message_default_status_treated_as_ok() -> None:
    """ToolMessage 不传 status 字段 → LangChain 默认 'success' → 'ok'。"""
    msg = ToolMessage(content="x", tool_call_id="3", name="t")
    part = part_from_tool_message(msg)
    assert part.status == "ok"


def test_tool_message_non_string_content_stringified() -> None:
    """部分工具会回 list/dict（多模态 / 结构化），统一 str() 兜底成字符串。"""
    msg = ToolMessage(
        content=[{"type": "text", "text": "hi"}],  # type: ignore[arg-type]
        tool_call_id="4",
        name="t",
    )
    part = part_from_tool_message(msg)
    # 内容不丢但已 stringify
    assert isinstance(part.content, str)
    assert "text" in part.content and "hi" in part.content


def test_part_from_tool_message_reads_artifact_file_parts() -> None:
    from agent_lg.transcript.parts import FilePart

    fp = FilePart(mime="image/png", ref="blob:abc", filename="x.png")
    msg = ToolMessage(
        content="已加载媒体文件 x.png", tool_call_id="c1", name="read_media_file",
        artifact=[fp],
    )
    tr = part_from_tool_message(msg)
    assert tr.content == "已加载媒体文件 x.png"
    assert len(tr.attachments) == 1
    assert tr.attachments[0].ref == "blob:abc"


def test_part_from_tool_message_no_artifact_empty_attachments() -> None:
    msg = ToolMessage(content="plain result", tool_call_id="c2", name="read_file")
    tr = part_from_tool_message(msg)
    assert tr.attachments == []


def test_part_from_tool_message_ignores_non_file_part_artifact() -> None:
    # artifact present but not FilePart list → defensive empty
    msg = ToolMessage(
        content="x", tool_call_id="c3", name="whatever", artifact={"not": "a list"}
    )
    tr = part_from_tool_message(msg)
    assert tr.attachments == []
