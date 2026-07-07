"""mcp/adapter.py: MCP tool 翻译 + 结果格式化。"""
from __future__ import annotations

from typing import Any

import pytest
from langchain_core.tools import BaseTool

from agent_lg.mcp.adapter import mcp_tool_to_base_tool


@pytest.fixture
def call_recorder():
    """记录 call_fn 被调用的 (tool_name, args),返回固定字符串结果。"""
    calls: list[tuple[str, dict[str, object]]] = []

    async def _fn(tool_name: str, args: dict[str, object]) -> str:
        calls.append((tool_name, args))
        return "ok:" + tool_name

    return _fn, calls


async def test_adapter_produces_base_tool_with_prefixed_name(
    make_mcp_tool, call_recorder,
) -> None:
    call_fn, _ = call_recorder
    mcp_tool = make_mcp_tool(name="read_file")
    bt = mcp_tool_to_base_tool(mcp_tool, server_name="filesystem", call_fn=call_fn)
    assert isinstance(bt, BaseTool)
    assert bt.name == "mcp__filesystem__read_file"


async def test_adapter_preserves_description(make_mcp_tool, call_recorder) -> None:
    call_fn, _ = call_recorder
    mcp_tool = make_mcp_tool(name="x", description="does a thing")
    bt = mcp_tool_to_base_tool(mcp_tool, server_name="s", call_fn=call_fn)
    assert bt.description == "does a thing"


async def test_adapter_builds_args_schema_from_input_schema(
    make_mcp_tool, call_recorder,
) -> None:
    call_fn, _ = call_recorder
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "n": {"type": "integer"},
        },
        "required": ["path"],
    }
    mcp_tool = make_mcp_tool(name="t", inputSchema=schema)
    bt = mcp_tool_to_base_tool(mcp_tool, server_name="s", call_fn=call_fn)
    args_schema = bt.args_schema
    assert args_schema is not None
    # LangChain 支持两种 args_schema: pydantic model class 或 dict schema。
    # 我们直接透传 dict 让 LangChain / LLM 层各自消化,这一步只断言拿得到即可。
    if isinstance(args_schema, dict):
        props = args_schema.get("properties", {})
    else:
        # pydantic model
        props = args_schema.model_json_schema().get("properties", {})
    assert "path" in props
    assert "n" in props


async def test_adapter_ainvoke_calls_call_fn(make_mcp_tool, call_recorder) -> None:
    call_fn, calls = call_recorder
    mcp_tool = make_mcp_tool(name="echo")
    bt = mcp_tool_to_base_tool(mcp_tool, server_name="srv", call_fn=call_fn)
    result = await bt.ainvoke({"msg": "hi"})
    assert result == "ok:echo"
    assert calls == [("echo", {"msg": "hi"})]


async def test_adapter_ainvoke_propagates_exception(make_mcp_tool) -> None:
    async def failing(_name: str, _args: dict[str, Any]) -> str:
        raise RuntimeError("bang")

    mcp_tool = make_mcp_tool(name="t")
    bt = mcp_tool_to_base_tool(mcp_tool, server_name="s", call_fn=failing)
    with pytest.raises(RuntimeError, match="bang"):
        await bt.ainvoke({"msg": "x"})


# ---------- format_tool_result ----------


def _make_result(
    content_items: list[dict[str, Any]],
    is_error: bool = False,
):
    """造一个 CallToolResult 实例。SDK 的 content 是 discriminated union,
    直接用 mcp.types 的构造函数。"""
    from mcp.types import CallToolResult

    return CallToolResult(content=content_items, isError=is_error)


def test_format_single_text_content() -> None:
    from agent_lg.mcp.adapter import format_tool_result

    result = _make_result([{"type": "text", "text": "hello"}])
    text, is_err = format_tool_result(result)
    assert text == "hello"
    assert is_err is False


def test_format_multiple_text_joined_by_newline() -> None:
    from agent_lg.mcp.adapter import format_tool_result

    result = _make_result([
        {"type": "text", "text": "line1"},
        {"type": "text", "text": "line2"},
    ])
    text, _ = format_tool_result(result)
    assert text == "line1\nline2"


def test_format_image_content_degrades_to_placeholder() -> None:
    from agent_lg.mcp.adapter import format_tool_result

    result = _make_result([
        {"type": "text", "text": "before"},
        {"type": "image", "data": "b64...", "mimeType": "image/png"},
        {"type": "text", "text": "after"},
    ])
    text, _ = format_tool_result(result)
    assert "before" in text
    assert "after" in text
    assert "[unsupported content type: image]" in text


def test_format_is_error_true_propagates() -> None:
    from agent_lg.mcp.adapter import format_tool_result

    result = _make_result([{"type": "text", "text": "boom"}], is_error=True)
    text, is_err = format_tool_result(result)
    assert text == "boom"
    assert is_err is True


def test_format_empty_content_returns_empty_string() -> None:
    from agent_lg.mcp.adapter import format_tool_result

    result = _make_result([])
    text, is_err = format_tool_result(result)
    assert text == ""
    assert is_err is False
