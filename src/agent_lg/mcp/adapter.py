"""MCP SDK 类型 ↔ LangChain BaseTool 翻译层。

两个纯函数:
- mcp_tool_to_base_tool: MCP Tool → StructuredTool(装 mcp__<server>__<tool> 前缀)
- format_tool_result:    CallToolResult → str(下一个 task 加)

这是本子系统"薄适配层"的核心,保证除 client.py 外没人碰 SDK 类型。
"""
from __future__ import annotations

from typing import Awaitable, Callable

from langchain_core.tools import BaseTool, StructuredTool
from mcp.types import Tool as MCPTool

# call_fn 契约:入参 (mcp tool_name, args dict) → 返回 str(已 format 过的 tool result)
_CallFn = Callable[[str, dict[str, object]], Awaitable[str]]


def mcp_tool_to_base_tool(
    mcp_tool: MCPTool,
    server_name: str,
    call_fn: _CallFn,
) -> BaseTool:
    """把 MCP Tool 翻译成 LangChain StructuredTool。

    - name:      mcp__<server>__<mcp_tool.name>
    - description: mcp_tool.description or ""
    - args_schema: 直接透传 mcp_tool.inputSchema (JSON Schema dict);
                   StructuredTool 支持 dict schema,LLM 层拿到会自己校验。
    - coroutine: 调 call_fn(mcp_tool.name, kwargs) 拿字符串返回

    call_fn 由 McpClient 提供(见 Task 11),内部走 session.call_tool。
    """
    prefixed_name = f"mcp__{server_name}__{mcp_tool.name}"
    original_name = mcp_tool.name

    async def _runner(**kwargs: object) -> str:
        return await call_fn(original_name, dict(kwargs))

    return StructuredTool.from_function(
        coroutine=_runner,
        name=prefixed_name,
        description=mcp_tool.description or "",
        args_schema=mcp_tool.inputSchema,  # JSON Schema dict; StructuredTool 支持
    )


def format_tool_result(result) -> tuple[str, bool]:  # type: ignore[no-untyped-def]
    """把 CallToolResult 翻译成 (text, is_error) 元组。

    参数不加 CallToolResult 类型注解是为了避免 import 时依赖 SDK 内部
    模块结构;调用方是 McpClient,该处保证类型正确。

    - 遍历 result.content:type=="text" 的 item 取其 .text
    - 其他类型 → "[unsupported content type: {type}]"
    - 多个 item 用 \n 连接
    - 空 content → ""
    - is_error 直接透传 result.isError
    """
    parts: list[str] = []
    for item in result.content:
        # SDK 的 content item 是 pydantic 模型,type 字段用 .type 属性访问
        kind = getattr(item, "type", None)
        if kind == "text":
            parts.append(getattr(item, "text", ""))
        else:
            parts.append(f"[unsupported content type: {kind}]")
    text = "\n".join(parts)
    is_error = bool(getattr(result, "isError", False))
    return text, is_error
