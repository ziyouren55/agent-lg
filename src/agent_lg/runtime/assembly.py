"""前端无关全装配：build_agent_runtime。

把 run_repl 的装配串收敛成单一可复用函数,repl 与 tui 共用(还 tui MVP §9 记的债)。
MCP start/stop 生命周期归调用方——helper 收**已启动的** manager,只消费 list_tools()。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from agent_lg.config.settings import Settings
from agent_lg.graphs import build_react_graph as _default_build_react_graph
from agent_lg.media.blob import BlobStore
from agent_lg.memory.assembly import MemoryComponents, build_memory_components
from agent_lg.mcp import McpManager
from agent_lg.prompts import DEFAULT_REACT_SYSTEM_PROMPT
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.compaction.estimate import build_tools_schema_text
from agent_lg.tools.assembly import assemble_tools as _default_assemble_tools
from agent_lg.tools.registry import ToolRegistry
from agent_lg.tools.wrap import wrap_tool
from agent_lg.runtime.subagent_assembly import assemble_subagent_tool

try:
    from agent_lg.skills import SkillRegistry  # 类型
except Exception:  # pragma: no cover
    SkillRegistry = Any  # type: ignore


@dataclass
class AgentRuntime:
    app: CompiledStateGraph
    tools: list[BaseTool]
    memory_components: MemoryComponents | None
    skill_registry: Any
    registry: ToolRegistry
    system_prompt_text: str
    tools_schema_text: str | None


async def build_agent_runtime(
    llm: BaseChatModel,
    settings: Settings,
    blob_store: BlobStore,
    *,
    mcp_manager: McpManager | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    on_call_snapshot: Callable[[list[Any]], None] | None = None,
    on_reply_snapshot: Callable[[Any], None] | None = None,
    _assemble_tools_fn: Any = None,
    _build_graph_fn: Any = None,
) -> AgentRuntime:
    """前端无关全装配。mcp_manager 由调用方 start;None 时不装 MCP。

    _assemble_tools_fn / _build_graph_fn: 测试专用注入口（保留 monkeypatch 缝）。
    生产代码传 None → 走默认实现。
    """
    assemble_tools = _assemble_tools_fn if _assemble_tools_fn is not None else _default_assemble_tools
    build_react_graph = _build_graph_fn if _build_graph_fn is not None else _default_build_react_graph

    memory_components = build_memory_components(settings, llm=llm)

    tools, registry, skill_registry = await assemble_tools(
        settings, blob_store, mcp_manager=mcp_manager
    )
    tools_with_spawn = assemble_subagent_tool(
        settings, tools, llm, timeout=settings.subagent_timeout_default_sec
    )
    tools_for_main_agent = tools_with_spawn
    if (
        memory_components is not None
        and settings.memory_enabled
        and settings.memory_remember_tool_enabled
    ):
        tools_for_main_agent = tools_with_spawn + [
            wrap_tool(memory_components.remember_tool, timeout=settings.tool_timeout_default_sec)
        ]

    app = build_react_graph(
        llm=llm,
        tools=tools_for_main_agent,
        checkpointer=checkpointer or InMemorySaver(serde=make_repl_serde()),
        blob_store=blob_store,
        on_call_snapshot=on_call_snapshot,
        on_reply_snapshot=on_reply_snapshot,
        system_prompt_provider=(
            memory_components.system_prompt_provider if memory_components is not None else None
        ),
        recall_provider=(
            memory_components.recall_provider if memory_components is not None else None
        ),
    )
    return AgentRuntime(
        app=app,
        tools=tools_for_main_agent,
        memory_components=memory_components,
        skill_registry=skill_registry,
        registry=registry,
        system_prompt_text=DEFAULT_REACT_SYSTEM_PROMPT,
        tools_schema_text=build_tools_schema_text(tools_for_main_agent),
    )
