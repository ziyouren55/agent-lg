"""build_tui_runtime：tui 全装配。

通过共享 build_agent_runtime helper（Task 1）完成全装配：
MCP / memory / subagent / snapshot sink。
mcp_manager 由 run_tui 构造 + start 后传入，生命周期归 App（Task 4）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from agent_lg.archive.paths import resolve_archive_dir
from agent_lg.archive.store import JsonlSessionStore, NullSessionStore, SessionStore
from agent_lg.config.settings import Settings
from agent_lg.llm import create_chat_model
from agent_lg.media.blob import BlobStore, FileBlobStore
from agent_lg.mcp import McpManager
from agent_lg.memory.assembly import MemoryComponents
from agent_lg.runtime.assembly import build_agent_runtime
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.runtime.recursion import RuntimeRecursionConfig


@dataclass
class TuiRuntime:
    """tui 运行时句柄：编译好的 graph + 全装配字段（供 slash / 状态栏 / resume 用）。"""

    app: CompiledStateGraph
    thread_id: str
    settings: Settings
    blob_store: BlobStore
    llm: BaseChatModel
    session_store: SessionStore
    recursion_config: RuntimeRecursionConfig
    system_prompt_text: str
    tools_schema_text: str | None
    mcp_manager: McpManager | None = None
    memory_components: MemoryComponents | None = None
    skill_registry: object | None = None


def _build_session_store(settings: Settings) -> SessionStore:
    if getattr(settings, "archive_enabled", False):
        return JsonlSessionStore(resolve_archive_dir(settings))
    return NullSessionStore()


async def build_tui_runtime(
    settings: Settings,
    *,
    llm: BaseChatModel | None = None,
    mcp_manager: McpManager | None = None,
    on_call_snapshot: Callable[[list[Any]], None] | None = None,
    on_reply_snapshot: Callable[[Any], None] | None = None,
) -> TuiRuntime:
    """全装配。mcp_manager 由 run_tui 构造+start 后传入(生命周期归 App)。

    on_call_snapshot / on_reply_snapshot：可选快照 sink，与 repl 的 holder 模式对称。
    run_tui 通过 holder dict + 闭包传入，App 构造后写入 holder 使快照写入 AgentTuiApp。
    """
    chat_model = llm if llm is not None else create_chat_model()
    blob_store = FileBlobStore(resolve_archive_dir(settings))
    agent_rt = await build_agent_runtime(
        chat_model,
        settings,
        blob_store,
        mcp_manager=mcp_manager,
        checkpointer=InMemorySaver(serde=make_repl_serde()),
        on_call_snapshot=on_call_snapshot,
        on_reply_snapshot=on_reply_snapshot,
    )
    return TuiRuntime(
        app=agent_rt.app,
        thread_id=uuid4().hex,
        settings=settings,
        blob_store=blob_store,
        llm=chat_model,
        session_store=_build_session_store(settings),
        recursion_config=RuntimeRecursionConfig.from_settings(settings),
        system_prompt_text=agent_rt.system_prompt_text,
        tools_schema_text=agent_rt.tools_schema_text,
        mcp_manager=mcp_manager,
        memory_components=agent_rt.memory_components,
        skill_registry=agent_rt.skill_registry,
    )
