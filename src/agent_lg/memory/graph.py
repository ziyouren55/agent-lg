"""记忆提炼图 (B2).

独立编译的 LangGraph: START → extract → write → END.

- extract 节点: 调用 LLMClient.call_structured(schema=ExtractResult) 判断哪些
  对话内容值得持久化。仅判断，不触碰文件系统。解析失败 → 空 ExtractResult，不崩。
- write 节点:  纯 Python，不调 LLM。将 extracted.memories 逐一构造 Memory 对象
  并通过 MemoryStore.write() 落盘，收集写出的文件名到 state["written"]。

调用方 (B4 scheduler) 负责:
  - 传入 new_messages (本轮对话消息)
  - 传入 manifest (已有记忆的 name+description 清单，供 LLM 查重/更新)
  - 传入 thread_id (写入 origin_session_id)
  - 以 fire-and-forget 方式 ainvoke

编译时不使用 checkpointer (后台一次性运行)。
"""
from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from typing_extensions import TypedDict

from agent_lg.llm.client import LLMClient
from agent_lg.memory.models import ExtractResult, Memory
from agent_lg.memory.prompts import EXTRACT_JUDGE_PROMPT
from agent_lg.memory.store import MemoryStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class MemoryGraphState(TypedDict):
    """State for the memory distillation graph.

    Caller initialises: new_messages, manifest, thread_id.
    Graph populates:    extracted (extract node), written (write node).
    """
    new_messages: list[BaseMessage]
    manifest: str          # existing memories' name+description, for dedup
    thread_id: str
    extracted: ExtractResult | None
    written: list[str]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_memory_graph(
    *,
    client: LLMClient,
    store: MemoryStore,
    today: str,
) -> CompiledStateGraph:
    """Wire START → extract → write → END and compile without a checkpointer.

    Args:
        client: LLMClient used for structured extraction (extract node only).
        store:  MemoryStore used to persist memories (write node only).
        today:  ISO date string injected as created_at (enables deterministic tests).

    Returns:
        A compiled StateGraph ready for ainvoke.
    """

    # ------------------------------------------------------------------
    # extract node
    # ------------------------------------------------------------------

    async def _extract(state: MemoryGraphState) -> dict[str, Any]:
        """Call the LLM judge; populate state['extracted'].

        The manifest is appended as a HumanMessage so the LLM can see what
        already exists and choose update_target accordingly.
        LLM only judges — never touches the filesystem.
        """
        new_messages: list[BaseMessage] = list(state.get("new_messages") or [])
        manifest: str = state.get("manifest") or ""

        # Append manifest as contextual hint if non-empty
        messages_for_llm: list[BaseMessage] = list(new_messages)
        if manifest:
            hint = (
                "以下是已有记忆清单（name + description），请在提炼时参考，"
                "若本次内容是对某条已有记忆的更新，请在 update_target 中填写该记忆的 name：\n\n"
                + manifest
            )
            messages_for_llm.append(HumanMessage(content=hint))

        try:
            result = await client.call_structured(
                schema=ExtractResult,
                system=EXTRACT_JUDGE_PROMPT,
                messages=messages_for_llm,
            )
        except Exception:
            logger.warning(
                "memory extract: call_structured raised unexpectedly", exc_info=True
            )
            return {"extracted": ExtractResult()}

        extracted = result.parsed
        if extracted is None:
            logger.warning(
                "memory extract: parse failure — parsing_error=%r raw=%r",
                result.parsing_error,
                getattr(result.raw, "content", result.raw),
            )
            return {"extracted": ExtractResult()}

        return {"extracted": extracted}

    # ------------------------------------------------------------------
    # write node
    # ------------------------------------------------------------------

    async def _write(state: MemoryGraphState) -> dict[str, Any]:
        """Persist each extracted memory to disk.  Pure Python — no LLM call.

        update_target semantics (from brief + constraints):
          - non-empty update_target → use it as Memory.name to overwrite the
            existing topic file (store.write uses name as the filename key).
          - strip .md suffix if the LLM accidentally included it.
        """
        extracted: ExtractResult | None = state.get("extracted")
        thread_id: str = state.get("thread_id") or ""
        written: list[str] = []

        if not extracted or not extracted.memories:
            return {"written": written}

        for em in extracted.memories:
            # Resolve effective name: update_target takes priority
            effective_name = em.update_target.removesuffix(".md") if em.update_target else em.name

            mem = Memory(
                name=effective_name,
                description=em.description,
                type=em.type,
                origin_session_id=thread_id,
                created_at=today,
                body=em.body,
            )
            try:
                store.write(mem)
                written.append(f"{effective_name}.md")
            except Exception:
                logger.warning(
                    "memory write: failed to write topic '%s'",
                    effective_name,
                    exc_info=True,
                )

        return {"written": written}

    # ------------------------------------------------------------------
    # Graph wiring
    # ------------------------------------------------------------------

    builder: StateGraph = StateGraph(MemoryGraphState)
    builder.add_node("extract", _extract)
    builder.add_node("write", _write)
    builder.add_edge(START, "extract")
    builder.add_edge("extract", "write")
    builder.add_edge("write", END)

    # No checkpointer — this graph is fire-and-forget background work
    return builder.compile()
