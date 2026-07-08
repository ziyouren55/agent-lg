"""单次模式：跑完即退；异常自然冒泡（决策 #12）。"""

from __future__ import annotations

import argparse
import asyncio
import logging

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from rich.console import Console

from agent_lg.cli.render import PanelRenderer, Renderer
from agent_lg.config.settings import Settings, get_settings
from agent_lg.mcp import McpManager
from agent_lg.runtime import run_turn
from agent_lg.runtime.recursion import RuntimeRecursionConfig
from agent_lg.graphs import build_react_graph
from agent_lg.llm import create_chat_model
from agent_lg.tools.assembly import assemble_tools

_logger = logging.getLogger(__name__)


async def _build_oneshot_app(
    settings: Settings,
    tools: list[BaseTool],
) -> CompiledStateGraph:
    """组装单次模式的 graph。不传 checkpointer：无状态一次性。

    负责:
    1. 构造 llm(一次性)
    2. 装配 subagent(Phase 2B §2.9):spawn_subagent tool 追加到 tools_for_main_agent
    3. build_react_graph(llm, tools_for_main_agent)

    装配契约:make_spawn_subagent_tool 收到的 main_tools = 入参 tools(装配前列表),
    executor 闭包捕获的引用不含 spawn_subagent。

    tools 由 run_oneshot 顶层传入,不在这里二次 assemble。
    """
    llm = create_chat_model()
    tools_for_main_agent = await _assemble_subagent_tool(settings, tools, llm)
    return build_react_graph(
        llm=llm,
        tools=tools_for_main_agent,
    )


async def _assemble_subagent_tool(
    settings: Settings,
    main_tools: list[BaseTool],
    llm: BaseChatModel,
) -> list[BaseTool]:
    """装配 spawn_subagent 工具并返回主 agent tools 列表(含 spawn_subagent)。

    装配契约(spec §2.9):
    - main_tools 是**装配前**的 assemble_tools 输出(不含 spawn_subagent)
    - executor 闭包捕获此引用 —— filter 出的 child_tools 必然不含 spawn_subagent
    - 若 subagent_registry 为空则原样返回 main_tools(不装 spawn_subagent)

    返回:主 agent 应用的 tools 列表(非空 registry 时比 main_tools 多一个元素)。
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
    spawn_subagent = wrap_tool(
        spawn_subagent_raw,
        timeout=settings.subagent_timeout_default_sec,
    )
    return main_tools + [spawn_subagent]


def _build_oneshot_renderer(console: Console, debug: bool) -> Renderer:
    return PanelRenderer(console, debug=debug)


async def run_oneshot(args: argparse.Namespace) -> None:
    """命令行单次任务入口。

    不 catch 任何异常：脚本化使用 (`agent-lg "..." || echo failed`) 要求
    退出码反映实际成功/失败，吃掉异常会破坏这个契约。

    Plan B: 顶层构造 McpManager(除非 --no-mcp / MCP_ENABLED=false),
    start 在 try 块内,stop 在 finally 兜底。
    """
    load_dotenv()
    console = Console()
    settings = get_settings()

    # Plan B: CLI flag 覆盖 Settings(仅本 session 生效,不写回 .env)
    if getattr(args, "mcp_debug", False):
        settings.mcp_debug = True

    # 构造 McpManager(除非 --no-mcp 或 MCP_ENABLED=false)
    mcp_disabled = getattr(args, "no_mcp", False) or not settings.mcp_enabled
    mcp_manager: McpManager | None = None
    if not mcp_disabled:
        cli_path = getattr(args, "mcp_config", None)
        mcp_manager = McpManager(settings=settings, cli_config_path=cli_path)

    # renderer 必须在 try 块前构造，才能在 finally 里安全调 finalize；
    # 它不依赖 tools/app，提前构造没有副作用。
    renderer = _build_oneshot_renderer(console, debug=args.debug)
    try:
        # MCP 服务器必须在 assemble_tools 之前 start：
        # McpSource.load() 调用 manager.list_tools()，若 manager 未连接则返回
        # []，导致 graph 以空 MCP 工具集冻结，LLM 看不到任何 mcp__* 工具。
        # Plan B Task 10: 走 banner，逐 server Rich Live tick。
        if mcp_manager is not None:
            from agent_lg.cli.banner import print_mcp_banner
            await print_mcp_banner(console, mcp_manager, debug=settings.mcp_debug)

        # 工具装配集中在顶层做一次(含 MCP tools)
        tools, registry = await assemble_tools(settings, mcp_manager=mcp_manager)
        _logger.info("loaded %d tools from %d sources", len(tools), len(registry))

        # _build_oneshot_app 内部负责 subagent 装配(Phase 2B §2.9)
        # 见 _build_oneshot_app 注释 + _assemble_subagent_tool
        app = await _build_oneshot_app(settings, tools)
        cfg = RuntimeRecursionConfig.from_settings(settings)
        await renderer.render(run_turn(app, args.prompt, recursion_config=cfg))
    finally:
        await renderer.finalize()
        if mcp_manager is not None:
            # 2026-07-08:方案三 shield 拆除是错的。MCP stdio_client 的 anyio
            # TaskGroup shutdown 时自身有 scope cancel 传播,与 SIGINT 无关 ——
            # /exit 也会撞。恢复 shield 补丁(见 repl.py 里的详细说明)。
            try:
                await asyncio.shield(mcp_manager.stop())
            except asyncio.CancelledError:
                pass

