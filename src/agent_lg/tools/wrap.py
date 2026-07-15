"""工具运行时纪律(A 层):wrap_tools 给所有工具兜底 token 检查 + timeout。

设计见 mydocs/specs/2026-06-05-tool-registry-and-wrap-design.md。

入口 current_token().raise_if_cancelled() 的主动机:**同步实现的工具**
(read_file / write_file / glob_search / task_write)没有 await 边界,
asyncio CancelledError 注入对它们无效。入口检查给"工具开始执行前"留一个
最后的取消窗口;运行中的同步工具仍然不可中断,timeout 是其唯一防线。

其他动机(引子):
- 已 schedule 但未真正运行的并行 tool task 能直接 raise,避免无谓启动
- 把入口 token 检查作为工具运行纪律写进文档,后人加新工具能看到 pattern

错误归一化:只归一化 TimeoutError → ToolError("Tool 'X' timed out after Ts"),
不加引导话(只报事实让 LLM 自己判断)。
CancelledError **不拦截**——上层 run_turn 的 cancel 补偿依赖它原样传播。
其他异常(包括工具自抛 ToolError)原样冒泡,由 ToolNode 转成 error ToolMessage。
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from agent_lg.errors import ToolError
from agent_lg.runtime.cancellation import current_token


def wrap_tool(t: BaseTool, *, timeout: float) -> BaseTool:
    """套一层薄包装。返回新 StructuredTool,原 tool 不动。

    用 StructuredTool.from_function 重建(不子类化 BaseTool)——
    pydantic v2 下 BaseTool 子类化有坑,from_function 是 LangChain 文档里
    给"包一层"用的标准入口。

    response_format 透传:content_and_artifact 工具(如 read_media_file)必须保留
    该契约,否则 artifact 被吞。内层 ainvoke 用普通 dict 调会返回 str(吞 artifact),
    用 ToolCall 格式调才返回带 artifact 的 ToolMessage;外层解包 ToolCall 时不保证
    透传 tool_call_id,故 content_and_artifact 分支用合成 id 稳定走 ToolCall 路径。
    见 mydocs/specs/2026-07-15-multimodal-tool-result-design.md §2.3。
    """
    response_format = getattr(t, "response_format", "content")

    async def _runner(**kwargs: Any) -> Any:
        current_token().raise_if_cancelled()
        tool_call_id = kwargs.pop("tool_call_id", None)
        try:
            if response_format == "content_and_artifact":
                # 用 ToolCall 格式调内层才能拿回 artifact(普通 dict 会吞掉它)。
                # 外层不保证透传 tool_call_id,fallback 合成 id 稳定走 ToolCall 路径。
                tm = await asyncio.wait_for(
                    t.ainvoke({
                        "name": t.name,
                        "args": kwargs,
                        "type": "tool_call",
                        "id": tool_call_id or "wrap-synthetic",
                    }),
                    timeout=timeout,
                )
                # 返回 (content, artifact) tuple 让外层 StructuredTool 二次封装。
                return tm.content, tm.artifact
            # content 工具:原逻辑不变。若内层含 InjectedToolCallId,ainvoke 必须用
            # ToolCall 格式(含顶层 tool_call_id)。
            if tool_call_id is not None:
                invoke_input: Any = {
                    "name": t.name,
                    "args": kwargs,
                    "type": "tool_call",
                    "id": tool_call_id,
                }
            else:
                invoke_input = kwargs
            return await asyncio.wait_for(
                t.ainvoke(invoke_input),
                timeout=timeout,
            )
        except asyncio.TimeoutError as exc:
            raise ToolError(
                f"Tool {t.name!r} timed out after {timeout}s"
            ) from exc

    return StructuredTool.from_function(
        coroutine=_runner,
        name=t.name,
        description=t.description,
        args_schema=t.args_schema,
        response_format=response_format,
    )


def wrap_tools(tools: list[BaseTool], *, timeout: float) -> list[BaseTool]:
    """对每个 tool 调 wrap_tool,返回新列表。"""
    return [wrap_tool(t, timeout=timeout) for t in tools]
