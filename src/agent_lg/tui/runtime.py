"""build_tui_runtime：tui MVP 最小装配（方案 B）。

只建流式需要的：create_chat_model + assemble_tools（仅内置工具，不接 MCP）
+ build_react_graph（无 memory / subagent / snapshot sink）。repl.py 零改动。

已知债务（spec §9）：与 run_repl 装配重叠 ~15 行。后续 spec 给 tui 加
MCP/memory/subagent 时抽共享 build_agent_runtime() helper（届时=当初方案 A）。
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from agent_lg.archive.paths import resolve_archive_dir
from agent_lg.config.settings import Settings
from agent_lg.graphs import build_react_graph
from agent_lg.llm import create_chat_model
from agent_lg.media.blob import FileBlobStore
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.tools.assembly import assemble_tools


@dataclass
class TuiRuntime:
    """tui 运行时句柄：编译好的 graph + 单会话 thread_id。"""

    app: CompiledStateGraph
    thread_id: str


async def build_tui_runtime(
    settings: Settings, *, llm: BaseChatModel | None = None
) -> TuiRuntime:
    """MVP 最小装配。llm 参数供测试注入 fake（None 时 create_chat_model）。"""
    chat_model = llm if llm is not None else create_chat_model()
    blob_store = FileBlobStore(resolve_archive_dir(settings))
    # MVP 不接 MCP：mcp_manager=None → 只装内置工具。
    tools, _registry, _skills = await assemble_tools(
        settings, blob_store, mcp_manager=None
    )
    app = build_react_graph(
        llm=chat_model,
        tools=tools,
        checkpointer=InMemorySaver(serde=make_repl_serde()),
        blob_store=blob_store,
    )
    return TuiRuntime(app=app, thread_id=uuid4().hex)
