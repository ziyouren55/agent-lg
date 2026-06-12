"""单次模式：跑完即退；异常自然冒泡（决策 #12）。"""

from __future__ import annotations

import argparse
import logging

from dotenv import load_dotenv
from langgraph.graph.state import CompiledStateGraph
from rich.console import Console

from agent_lg.cli.render import PanelRenderer, Renderer
from agent_lg.config.settings import get_settings
from agent_lg.runtime import run_turn
from agent_lg.graphs import build_react_graph
from agent_lg.llm import create_chat_model
from agent_lg.tools.assembly import assemble_tools

_logger = logging.getLogger(__name__)


async def _build_oneshot_app() -> CompiledStateGraph:
    """组装单次模式的 graph。不传 checkpointer：无状态一次性。"""
    settings = get_settings()
    tools, registry = await assemble_tools(settings)
    _logger.info("loaded %d tools from %d sources", len(tools), len(registry))
    return build_react_graph(
        llm=create_chat_model(),
        tools=tools,
    )


def _build_oneshot_renderer(console: Console, debug: bool) -> Renderer:
    return PanelRenderer(console, debug=debug)


async def run_oneshot(args: argparse.Namespace) -> None:
    """命令行单次任务入口。

    不 catch 任何异常：脚本化使用 (`agent-lg "..." || echo failed`) 要求
    退出码反映实际成功/失败，吃掉异常会破坏这个契约。
    """
    load_dotenv()
    console = Console()
    settings = get_settings()
    app = await _build_oneshot_app()
    renderer = _build_oneshot_renderer(console, debug=args.debug)
    from agent_lg.runtime.recursion import RuntimeRecursionConfig
    cfg = RuntimeRecursionConfig.from_settings(settings)
    try:
        await renderer.render(run_turn(app, args.prompt, recursion_config=cfg))
    finally:
        await renderer.finalize()
