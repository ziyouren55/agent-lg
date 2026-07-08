"""Subagent 子模块(Phase 2B)。

- spec.py: SubAgentSpec 数据类
- registry.py: SubAgentRegistry 容器
- builtin.py: 首版 builtin profile(RESEARCHER)
- executor.py: run_subagent 主体

设计见 mydocs/specs/2026-07-08-subagent-design.md §2.3-§2.6。
"""

from agent_lg.agents.builtin import BUILTIN_SUBAGENTS, RESEARCHER
from agent_lg.agents.executor import run_subagent
from agent_lg.agents.registry import SubAgentRegistry
from agent_lg.agents.spec import SubAgentSpec

__all__ = [
    "SubAgentSpec",
    "SubAgentRegistry",
    "RESEARCHER",
    "BUILTIN_SUBAGENTS",
    "run_subagent",
]
