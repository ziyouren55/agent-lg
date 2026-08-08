"""SlashContext Protocol:slash handler 依赖的属性/方法契约(非 Repl 类型本身)。

Repl 隐式满足;AgentTuiApp 显式实现。recon 摸清的全字段见下。
"""
from __future__ import annotations
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class SlashContext(Protocol):
    console: Any            # Repl=rich Console;tui=_TuiSlashConsole(print/print_exception)
    thread_id: str
    app: Any                # CompiledStateGraph
    settings: Any
    recursion_config: Any
    session_store: Any
    llm: Any
    _last_input_tokens: int
    _last_transcript: list
    _last_call_snapshot: Any
    _last_reply_snapshot: Any
    _tools_schema_text: str | None
    _system_prompt_text: str
    _mcp_manager: Any
    _skill_registry: Any
    _resume_lock_stack: Any

    async def _run_compact_now(self) -> None: ...
    async def run_turn_text(self, text: str) -> None: ...  # /skill 桥;tui 起 worker
