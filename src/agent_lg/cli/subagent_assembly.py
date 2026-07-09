"""subagent 装配工具函数 —— oneshot.py 与 repl.py 共用。

装配契约(spec §2.9):
- main_tools 是 assemble_tools 输出的**装配前**列表(不含 spawn_subagent)
- executor 闭包捕获 main_tools —— filter 出的 child_tools 必然不含 spawn_subagent
- 若 subagent_registry 为空则原样返回 main_tools(不装 spawn_subagent)
"""

from __future__ import annotations

__all__ = ["assemble_subagent_tool"]

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool

from agent_lg.config.settings import Settings


def assemble_subagent_tool(
    settings: Settings,
    main_tools: list[BaseTool],
    llm: BaseChatModel,
    timeout: float | None = None,
) -> list[BaseTool]:
    """装配 spawn_subagent 工具并返回主 agent tools 列表(含 spawn_subagent)。

    参数:
        settings: 全局 Settings。
        main_tools: **装配前**的 assemble_tools 输出(不含 spawn_subagent)。
        llm: 主 agent 的 LLM 实例,executor 复用(future work: model_override)。
        timeout: wrap_tool 超时秒数。None 时从 settings.subagent_timeout_default_sec 读取。

    返回:
        主 agent 应用的 tools 列表。非空 registry 时比 main_tools 多一个 spawn_subagent。
        registry 为空时原样返回 main_tools。
    """
    from agent_lg.agents import BUILTIN_SUBAGENTS, SubAgentRegistry
    from agent_lg.tools.spawn_subagent import make_spawn_subagent_tool
    from agent_lg.tools.wrap import wrap_tool

    subagent_registry = SubAgentRegistry()
    for spec in BUILTIN_SUBAGENTS:
        subagent_registry.register(spec)

    if len(subagent_registry) == 0:
        return main_tools

    spawn_subagent_raw = make_spawn_subagent_tool(
        subagent_registry=subagent_registry,
        main_tools=main_tools,  # 装配前列表(不含 spawn_subagent)
        settings=settings,
        llm=llm,
    )
    _timeout = timeout if timeout is not None else settings.subagent_timeout_default_sec
    spawn_subagent = wrap_tool(
        spawn_subagent_raw,
        timeout=_timeout,
    )
    return main_tools + [spawn_subagent]
