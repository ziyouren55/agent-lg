"""单次模式：跑完即退；异常自然冒泡（决策 #12）。"""

from __future__ import annotations

import argparse
import logging

from dotenv import load_dotenv
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from rich.console import Console

from agent_lg.cli.render import PanelRenderer, Renderer
from agent_lg.runtime.subagent_assembly import assemble_subagent_tool
from agent_lg.config.settings import Settings, get_settings
from agent_lg.mcp import McpManager
from agent_lg.media.blob import BlobStore, FileBlobStore
from agent_lg.runtime import run_turn
from agent_lg.runtime.recursion import RuntimeRecursionConfig
from agent_lg.graphs import build_react_graph
from agent_lg.llm import create_chat_model
from agent_lg.tools.assembly import assemble_tools

from agent_lg.archive.paths import resolve_archive_dir

_logger = logging.getLogger(__name__)


async def _build_oneshot_app(
    settings: Settings,
    tools: list[BaseTool],
    blob_store: BlobStore,
    *,
    memory_components=None,  # type: ignore[assignment]  # MemoryComponents | None
    system_prompt_provider=None,  # type: ignore[assignment]  # Callable[[], str] | None
    recall_provider=None,  # type: ignore[assignment]  # Callable[[], str] | None
) -> CompiledStateGraph:
    """组装单次模式的 graph。不传 checkpointer：无状态一次性。

    负责:
    1. 构造 llm(一次性)
    2. 装配 subagent(Phase 2B §2.9):assemble_subagent_tool 收到 pre-remember tools，
       子 agent child_tools 来源不含 remember（CC 对齐:subagent 不蒸馏记忆）。
    3. 追加 remember 工具到主 agent tools（仅 memory_enabled 时）
    4. build_react_graph(llm, main_agent_tools)

    装配契约:assemble_subagent_tool 收到的 main_tools = 入参 tools(装配前列表, 不含 remember),
    executor 闭包捕获的引用不含 remember。

    tools 由 run_oneshot 顶层传入,不在这里二次 assemble。
    """
    from agent_lg.tools.wrap import wrap_tool as _wrap_tool
    llm = create_chat_model()
    # subagent 装配先于 remember：保证 child_tools 来源不含 remember
    tools_with_spawn = assemble_subagent_tool(settings, tools, llm, timeout=settings.subagent_timeout_default_sec)
    # remember 只给主 agent，追加在 subagent 装配之后
    # memory_remember_tool_enabled=False → 主 agent 不拿 remember(路1 消失)，路2 独立照跑。
    main_agent_tools = tools_with_spawn
    if (
        memory_components is not None
        and getattr(settings, "memory_enabled", False)
        and getattr(settings, "memory_remember_tool_enabled", True)
    ):
        main_agent_tools = tools_with_spawn + [_wrap_tool(
            memory_components.remember_tool,
            timeout=getattr(settings, "tool_timeout_default_sec", 30.0),
        )]
    return build_react_graph(
        llm=llm,
        tools=main_agent_tools,
        blob_store=blob_store,
        system_prompt_provider=system_prompt_provider,
        recall_provider=recall_provider,
    )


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

        # 权限上下文：oneshot 模式 interactive=False，审批降级为直接 allow（不挂起）
        from agent_lg.permissions.context import set_permission_context
        set_permission_context(interactive=False)

        # B6: 记忆子系统四件套 — 单一构造点（memory_enabled=False → None）
        from agent_lg.memory.assembly import build_memory_components
        llm = create_chat_model()
        memory_components = build_memory_components(settings, llm=llm)

        # 工具装配集中在顶层做一次。
        # 注意:remember 必须在 assemble_subagent_tool 之后追加——
        # spec §2.9 + CC 对齐:subagent 不蒸馏记忆，不得收到 remember 工具。
        # _build_oneshot_app 内部的 assemble_subagent_tool 收到的 tools 参数
        # 必须不含 remember，否则 executor 的 child_tools 过滤会把 remember
        # 漏给子 agent。remember 由 _build_oneshot_app 接收后追加到主 agent list。
        # 走 assemble_tools（保持模块级名字可 monkeypatch）。
        blob_store = FileBlobStore(resolve_archive_dir(settings))
        tools, registry, _skill_registry = await assemble_tools(settings, blob_store, mcp_manager=mcp_manager)
        _logger.info("loaded %d tools from %d sources", len(tools), len(registry))

        # _build_oneshot_app 内部负责:
        #   1. assemble_subagent_tool(tools) — pre-remember 列表作为 child_tools 来源
        #   2. 追加 remember 到主 agent（仅 memory_enabled 时）
        # 见 _build_oneshot_app 注释 + assemble_subagent_tool
        app = await _build_oneshot_app(
            settings, tools, blob_store,
            memory_components=memory_components,
            system_prompt_provider=(
                memory_components.system_prompt_provider
                if memory_components is not None else None
            ),
            recall_provider=(
                memory_components.recall_provider
                if memory_components is not None else None
            ),
        )
        cfg = RuntimeRecursionConfig.from_settings(settings)
        # 懒 import _build_session_store: 与 main.py 对齐,避免在 oneshot import 时
        # 就拉起 repl.py 的重依赖链 (prompt_toolkit / McpManager / build_react_graph),
        # 同时规避 repl↔oneshot 潜在循环 import。
        from agent_lg.cli.repl import _build_session_store

        # B6: recall prefetch（A6）— memory_components 非 None 且 memory_enabled 时
        # 在 turn 前预取 recall 串,写进 recall_provider 背后的 per-turn holder。
        # 投影层(build_react_graph 已接 recall_provider)每 call_llm 读它,临时
        # 追加 HumanMessage,不进 transcript/archive。run_turn 保持模块级名字
        # （单元测试 monkeypatch 依赖它）。oneshot 单次无状态,进程退出即清,无需 finally。
        if memory_components is not None and getattr(settings, "memory_enabled", False):
            try:
                from agent_lg.memory.recall import recall_memories
                recall_reminder = await recall_memories(
                    store=memory_components.store,
                    client=memory_components.llm_client,
                    query=args.prompt,
                    top_k=getattr(settings, "memory_recall_top_k", 5),
                    freshness_warn_days=getattr(settings, "memory_freshness_warn_days", 7),
                )
                if recall_reminder:
                    memory_components._recall_holder["recall"] = recall_reminder
            except Exception:
                _logger.warning("oneshot recall_memories failed, continuing without recall", exc_info=True)

        await renderer.render(
            run_turn(
                app, args.prompt,
                recursion_config=cfg,
                session_store=_build_session_store(settings),
                # oneshot 无 thread_id → extraction 自然跳过
            )
        )
    finally:
        await renderer.finalize()
        if mcp_manager is not None:
            # 形态① lifecycle task:enter/exit 同 task,shutdown 不撞 anyio scope,
            # 无需 shield(见 repl.py 同段说明)。
            await mcp_manager.stop()

