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
    该契约,否则 artifact 被吞。为拿回 (content, artifact) 且**不冒泡内层事件**,
    直接调内层 StructuredTool 的底层 .func/.coroutine(它们原样返回 tuple),而非
    t.ainvoke() —— 后者会嵌套触发内层 on_tool_end,导致外层 astream 出现两次带
    ToolMessage 的 on_tool_end(CLI render 挡不住 → 面板画两次)。
    见 mydocs/specs/2026-07-15-multimodal-tool-result-design.md §2.3。
    """
    response_format = getattr(t, "response_format", "content")
    # content_and_artifact 分支直调底层原函数(不触发嵌套事件);仅 StructuredTool
    # 挂 .func/.coroutine。非 StructuredTool 的 c_and_a 工具(理论上,当前项目无)
    # 无底层函数可直调,兜底走 ToolCall-ainvoke(功能正确,代价是那次会冒泡内层事件)。
    inner_func = getattr(t, "func", None)
    inner_coro = getattr(t, "coroutine", None)

    async def _runner(**kwargs: Any) -> Any:
        current_token().raise_if_cancelled()
        tool_call_id = kwargs.pop("tool_call_id", None)
        # 审批关口：tool_call_id 已 pop，kwargs 是干净的工具参数。
        # 延迟 import 避免模块级 tools→permissions 循环（permissions 不 import tools）。
        from agent_lg.config.settings import get_settings  # noqa: PLC0415
        from agent_lg.permissions import check_permission  # noqa: PLC0415
        from agent_lg.permissions.context import current_ruleset, is_interactive  # noqa: PLC0415
        _decision = await check_permission(
            tool_name=t.name,
            tool_args=kwargs,
            session_ruleset=current_ruleset(),
            enabled=get_settings().permission_enabled,
            interactive=is_interactive(),
        )
        if _decision == "deny":
            raise ToolError(f"Tool {t.name!r} denied by user")
        try:
            if response_format == "content_and_artifact":
                # 直调底层原函数拿 (content, artifact),不经 t.ainvoke → 不冒泡内层事件。
                if inner_coro is not None:
                    content_artifact = await asyncio.wait_for(
                        inner_coro(**kwargs), timeout=timeout
                    )
                elif inner_func is not None:
                    content_artifact = await asyncio.wait_for(
                        asyncio.to_thread(inner_func, **kwargs), timeout=timeout
                    )
                else:
                    # 兜底:无底层函数(非 StructuredTool),退回 ToolCall-ainvoke。
                    tm = await asyncio.wait_for(
                        t.ainvoke({
                            "name": t.name,
                            "args": kwargs,
                            "type": "tool_call",
                            "id": tool_call_id or "wrap-synthetic",
                        }),
                        timeout=timeout,
                    )
                    return tm.content, tm.artifact
                # 底层原函数返回 (content, artifact) tuple,外层 StructuredTool 二次封装。
                return content_artifact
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
