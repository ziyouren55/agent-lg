"""上下文工程模块：prune + Compact + assembly（初始 state 字段权威）。

设计见 mydocs/specs/2026-05-31-prune-context-design.md
        mydocs/specs/2026-07-16-context-assembly-cohesion-design.md
"""

from __future__ import annotations

from agent_lg.context.assembly import base_state_fields, build_turn_inputs
from agent_lg.context.prune import PruneStats, prune_parts_for_llm

__all__ = [
    "PruneStats",
    "base_state_fields",
    "build_turn_inputs",
    "prune_parts_for_llm",
]
