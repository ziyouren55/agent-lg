"""spawn_subagent 工具工厂(Phase 2B §2.7)。

主 LLM 通过这个工具委派子任务:tool_call(spawn_subagent, {agent_name: ..., prompt: ...})。
装配阶段一次性构造,闭包捕获 collaborators(registry / main_tools / settings / llm)。

description 里动态罗列已注册的 subagent name + description 段 —— LLM 在 tool schema
里看到"我有哪些 subagent 可选",不需要外部文档。

关联 spec: mydocs/specs/2026-07-08-subagent-design.md §2.7
"""

from __future__ import annotations

from typing import Annotated

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, InjectedToolCallId, tool

from agent_lg.agents.executor import run_subagent
from agent_lg.agents.registry import SubAgentRegistry
from agent_lg.config.settings import Settings


def make_spawn_subagent_tool(
    *,
    subagent_registry: SubAgentRegistry,
    main_tools: list[BaseTool],
    settings: Settings,
    llm: BaseChatModel,
) -> BaseTool:
    """工厂函数。装配阶段一次性构造,闭包捕获 collaborators。

    description 里动态罗列已注册的 subagent name + description —— LLM 在
    tool schema 里看到"我有哪些 subagent 可选"。

    Args:
        subagent_registry: 装配阶段构造的 registry(CLI 层持有)。
        main_tools: **装配前** 的主 tools 列表(**不含** spawn_subagent 本身)。
            executor 按 spec.allowed_tools 过滤,子 subagent 拿到过滤后子集。
            契约:调用方必须保证 main_tools **不含** spawn_subagent —— 见 §2.9。
        settings: 全局 Settings(用于 react_soft_limit / recursion 配置)。
        llm: 复用主 agent 的 LLM 实例。

    Returns:
        BaseTool 实例,name="spawn_subagent",description 动态生成。

    Raises:
        ValueError: registry 为空。装配层应先判 `len(registry) == 0` 跳过工具装配。
    """
    specs = subagent_registry.list_specs()
    if not specs:
        raise ValueError("no subagent registered; spawn_subagent tool unusable")

    agent_menu = "\n".join(f"- {s.name}: {s.description}" for s in specs)
    tool_description = (
        "启动一个 subagent 执行子任务。适合:需要独立上下文、独立工具子集的"
        "长子任务,避免污染主对话。\n\n"
        "何时用:\n"
        "- 子任务需要探索性调工具 5+ 次\n"
        "- 子任务的中间结果对主对话无价值(只关心最终结论)\n\n"
        f"可选 agent_name(选与任务最匹配的):\n{agent_menu}"
    )

    @tool("spawn_subagent", description=tool_description)
    async def spawn_subagent(
        agent_name: str,
        prompt: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> str:
        """
        Args:
            agent_name: 见 tool description。
            prompt: 给 subagent 的任务描述。写得越具体越好。
        """
        # tool_call_id 由 ToolNode 运行时自动注入（InjectedToolCallId），
        # LLM 看不到此参数。透传给 executor 建立父子语义边界（Q11-B'）。
        return await run_subagent(
            agent_name=agent_name,
            prompt=prompt,
            tool_call_id=tool_call_id,
            subagent_registry=subagent_registry,
            main_tools=main_tools,
            settings=settings,
            llm=llm,
        )

    return spawn_subagent
