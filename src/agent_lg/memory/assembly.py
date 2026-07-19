"""B6: 记忆子系统运行时装配层。

单一位置构造 MemoryStore 并派生四件套：
  - system_prompt_provider (A5) — 传给 build_react_graph
  - recall prefetch (A6) — turn 开始时调 recall_memories，结果作 recall_reminder
  - remember 工具 (B5) — 加入主 agent tools（不加给 subagent）
  - MemoryExtractionScheduler (B4) — turn 结束后 fire-and-forget schedule

公开接口：
  MemoryComponents  — 装配结果数据类（按需 None guard 使用）
  build_memory_components(settings, *, memory_dir, llm, today) → MemoryComponents | None
  run_turn_with_memory(app, user_input, *, thread_id, ...) → AsyncIterator
  assemble_tools_with_memory(settings, blob_store, ...) → (tools, registry, skill_registry)

开关语义：
  memory_enabled=False  → build_memory_components 返 None → 无 recall/system_suffix/remember_tool
  memory_extract_enabled=False → scheduler 不 schedule（run_turn_with_memory 内门控）
  两者都关  → run_turn_with_memory 行为与 run_turn 逐字等价
"""
from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool

from agent_lg.config.settings import Settings
from agent_lg.memory.cursor import CursorStore
from agent_lg.memory.paths import resolve_memory_dir
from agent_lg.memory.recall import recall_memories
from agent_lg.memory.scheduler import MemoryExtractionScheduler
from agent_lg.memory.store import MemoryStore
from agent_lg.memory.system_prompt import build_memory_system_suffix
from agent_lg.runtime.cancellation import CancellationToken
from agent_lg.runtime.turn import run_turn
from agent_lg.transcript.parts import Part
from agent_lg.utils.event_log import EventLogSink
from agent_lg.runtime.recursion import RuntimeRecursionConfig
from agent_lg.archive.store import SessionStore
from agent_lg.transcript import FilePart

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data class for assembled components
# ---------------------------------------------------------------------------


@dataclass
class MemoryComponents:
    """装配结果：MemoryStore 派生的所有可注入件。"""

    store: MemoryStore
    cursor_store: CursorStore
    scheduler: MemoryExtractionScheduler
    remember_tool: BaseTool
    system_prompt_provider: Callable[[], str]

    # recall_provider (A6 修复):投影层动态注入用。build_react_graph 收它,
    # 每次 call_llm 调一次取当前 turn 的召回正文。run_turn_with_memory 在
    # turn 前把召回串写进背后的 holder,turn 后清空(见 _recall_holder)。
    recall_provider: Callable[[], str]
    _recall_holder: dict[str, str]

    # For recall calls at turn-start
    llm_client: Any  # LLMClient — 避免 memory/ 层 import graphs/; caller 注入
    settings: Settings


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_memory_components(
    settings: Settings,
    *,
    memory_dir: Path | None = None,
    llm: BaseChatModel | None = None,
    today: str | None = None,
    project_root: Path | None = None,
) -> MemoryComponents | None:
    """构造 MemoryStore 并派生四件套。

    Args:
        settings: 全局 Settings。memory_enabled=False 时直接返回 None。
        memory_dir: 覆盖 resolve_memory_dir(settings)（方便测试注入）。
        llm: 用于 recall + memory graph 的 BaseChatModel。
             None 时从 create_chat_model() 取（生产路径）。
        today: 注入今日日期（"YYYY-MM-DD"）。None 时用 datetime.date.today()。
        project_root: 覆盖 Path.cwd()（A5 定位 CLAUDE.md）。

    Returns:
        MemoryComponents，或 None（memory_enabled=False）。
    """
    if not getattr(settings, "memory_enabled", False):
        return None

    # --- 基础依赖 ---
    effective_memory_dir = memory_dir or resolve_memory_dir(settings)
    effective_today = today or datetime.date.today().isoformat()
    effective_project_root = project_root or Path.cwd()

    store = MemoryStore(effective_memory_dir)
    cursor_store = CursorStore(effective_memory_dir)

    # --- LLM client for recall + memory graph ---
    if llm is None:
        from agent_lg.llm import create_chat_model
        llm = create_chat_model()

    from agent_lg.llm.client import DefaultLLMClient
    from agent_lg.llm.factory import resolve_client_protocol
    client = DefaultLLMClient(llm, provider=resolve_client_protocol(settings))

    # --- Memory extraction graph (B2) ---
    from agent_lg.memory.graph import build_memory_graph
    memory_graph = build_memory_graph(
        client=client,
        store=store,
        today=effective_today,
    )

    # --- Scheduler (B4) ---
    # make_token produces an independent config per background run —
    # background extraction must not inherit the main turn's cancellation scope.
    def _make_token() -> dict[str, Any]:
        return {}  # memory graph compiled without checkpointer — empty config

    scheduler = MemoryExtractionScheduler(
        graph=memory_graph,
        cursor_store=cursor_store,
        make_token=_make_token,
    )

    # --- System prompt provider (A5) ---
    # Closure captures store + project_root; called per call_llm node.
    def _system_prompt_provider() -> str:
        try:
            return build_memory_system_suffix(
                project_root=effective_project_root,
                store=store,
            )
        except Exception:
            logger.warning(
                "build_memory_system_suffix failed, returning ''", exc_info=True
            )
            return ""

    # --- Recall provider (A6 修复) —
    # per-turn 可变 holder(仿 _thread_id_holder):build_react_graph 收
    # recall_provider,每次 call_llm 调它取当前 turn 召回正文。run_turn_with_memory
    # turn 前写、turn 后清。空串 → 投影层不追加(逐字等价无召回)。
    _recall_holder: dict[str, str] = {"recall": ""}

    def _recall_provider() -> str:
        return _recall_holder["recall"]

    # --- Remember tool (B5) —
    # thread_id_getter is set to a placeholder here; the caller can replace it
    # if the thread_id is not yet known at assembly time (e.g. REPL creates
    # thread_id after build_memory_components). See assemble_tools_with_memory.
    from agent_lg.tools.remember import make_remember_tool
    _thread_id_holder: dict[str, str] = {"thread_id": ""}

    def _thread_id_getter() -> str:
        return _thread_id_holder["thread_id"]

    remember_tool = make_remember_tool(
        store=store,
        thread_id_getter=_thread_id_getter,
        today=effective_today,
    )
    # Attach the holder so callers can set the thread_id after construction
    remember_tool._thread_id_holder = _thread_id_holder  # type: ignore[attr-defined]

    return MemoryComponents(
        store=store,
        cursor_store=cursor_store,
        scheduler=scheduler,
        remember_tool=remember_tool,
        system_prompt_provider=_system_prompt_provider,
        recall_provider=_recall_provider,
        _recall_holder=_recall_holder,
        llm_client=client,
        settings=settings,
    )


# ---------------------------------------------------------------------------
# run_turn_with_memory: drop-in wrapper for the main agent turn path
# ---------------------------------------------------------------------------


async def run_turn_with_memory(
    app: Any,
    user_input: str,
    *,
    thread_id: str | None = None,
    token: CancellationToken | None = None,
    sink: EventLogSink | None = None,
    recursion_config: RuntimeRecursionConfig | None = None,
    history_parts: list[Part] | None = None,
    archive_thread_id: str | None = None,
    session_store: SessionStore | None = None,
    attachments: list[FilePart] | None = None,
    # Memory-specific injections (all optional — when None, behaves like run_turn)
    memory_components: MemoryComponents | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """主 agent turn 入口：在 run_turn 外加 recall prefetch + post-turn extraction.

    - recall prefetch (A6): turn 开始前调 recall_memories（memory_enabled 门控）。
    - post-turn extraction (B6): turn 结束后 fire-and-forget scheduler.schedule。
    - 两者都关（或 memory_components=None）→ 行为与 run_turn 逐字等价。

    这是一个 async generator；使用方 `async for ev in run_turn_with_memory(...)`.
    """
    settings_: Settings | None = None
    recall_reminder: str | None = None

    if memory_components is not None:
        settings_ = memory_components.settings

        # --- Recall prefetch (A6) — on the critical path but gated ---
        if settings_.memory_enabled:
            try:
                recall_reminder = await recall_memories(
                    store=memory_components.store,
                    client=memory_components.llm_client,
                    query=user_input,
                    top_k=settings_.memory_recall_top_k,
                    freshness_warn_days=settings_.memory_freshness_warn_days,
                )
            except Exception:
                logger.warning(
                    "recall_memories failed at turn start, continuing without recall",
                    exc_info=True,
                )
                recall_reminder = None

    # --- Delegate to run_turn ---
    # 召回正文写进 per-turn holder(而非透传 run_turn):投影层 recall_provider
    # (已在 build_react_graph 时接入)每次 call_llm 读它,临时追加 HumanMessage,
    # 不写 transcript/archive。turn 后 finally 清空,防止下轮读到上轮召回。
    if memory_components is not None and recall_reminder:
        memory_components._recall_holder["recall"] = recall_reminder
    try:
        async for ev in run_turn(
            app,
            user_input,
            thread_id=thread_id,
            token=token,
            sink=sink,
            recursion_config=recursion_config,
            history_parts=history_parts,
            archive_thread_id=archive_thread_id,
            session_store=session_store,
            attachments=attachments,
        ):
            yield ev
    finally:
        if memory_components is not None:
            memory_components._recall_holder["recall"] = ""

    # --- Post-turn extraction (B6) — fire-and-forget, AFTER yield ---
    if (
        memory_components is not None
        and settings_ is not None
        and settings_.memory_extract_enabled
        and thread_id is not None
    ):
        try:
            # Get final transcript from app state
            from langgraph.graph.state import CompiledStateGraph
            config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
            snapshot = await app.aget_state(config)
            final_transcript: list[Part] = snapshot.values.get("transcript", []) or []
            if final_transcript:
                memory_components.scheduler.schedule(thread_id, final_transcript)
        except Exception:
            logger.warning(
                "Failed to schedule memory extraction for thread %r — skipping",
                thread_id,
                exc_info=True,
            )


# ---------------------------------------------------------------------------
# assemble_tools_with_memory: extends assemble_tools with optional remember tool
# ---------------------------------------------------------------------------


async def assemble_tools_with_memory(
    settings: Settings,
    blob_store: Any,
    *,
    mcp_manager: Any | None = None,
    memory_components: MemoryComponents | None = None,
) -> tuple[list[BaseTool], Any, Any]:
    """装配工具 + 可选 remember 工具（主 agent 专属，subagent 不含）。

    memory_components=None 时等价 assemble_tools(settings, blob_store, mcp_manager)。
    memory_components 非 None 且 memory_enabled 时追加 remember 工具到列表末。

    Returns:
        (tools, registry, skill_registry) — 同 assemble_tools。
    """
    from agent_lg.tools.assembly import assemble_tools
    from agent_lg.tools.wrap import wrap_tool

    tools, registry, skill_registry = await assemble_tools(
        settings, blob_store, mcp_manager=mcp_manager
    )

    if (
        memory_components is not None
        and getattr(settings, "memory_enabled", False)
        and getattr(settings, "memory_remember_tool_enabled", True)
    ):
        # Wrap with same default timeout as builtin tools
        wrapped_remember = wrap_tool(
            memory_components.remember_tool,
            timeout=getattr(settings, "tool_timeout_default_sec", 30.0),
        )
        tools = tools + [wrapped_remember]

    return tools, registry, skill_registry
