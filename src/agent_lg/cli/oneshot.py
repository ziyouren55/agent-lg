"""单次模式：跑完即退；异常自然冒泡（决策 #12）。"""

from __future__ import annotations

import argparse

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from rich.console import Console

from agent_lg.cli.render import PanelRenderer, Renderer
from agent_lg.graphs import build_react_graph
from agent_lg.llm import create_chat_model
from agent_lg.tools import BUILTIN_TOOLS


def _build_oneshot_app() -> CompiledStateGraph:
    """组装单次模式的 graph。不传 checkpointer：无状态一次性。"""
    return build_react_graph(
        llm=create_chat_model(),
        tools=BUILTIN_TOOLS,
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
    app = _build_oneshot_app()
    renderer = _build_oneshot_renderer(console, debug=args.debug)
    inputs = {
        "messages": [HumanMessage(content=args.prompt)],
        "reflection_count": 0,
        "reflection_events": [],
    }
    try:
        await renderer.render(app.astream_events(inputs, version="v2"))
    finally:
        await renderer.finalize()
