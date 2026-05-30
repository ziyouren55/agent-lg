"""Reflection 节点子模块。详细设计见 mydocs/specs/2026-05-30-reflection-design.md。"""

from __future__ import annotations

from agent_lg.graphs.reflection.node import make_reflect_node
from agent_lg.graphs.reflection.policy import should_reflect
from agent_lg.graphs.reflection.schema import ReflectionEvent, ReflectionVerdict

__all__ = [
    "ReflectionEvent",
    "ReflectionVerdict",
    "make_reflect_node",
    "should_reflect",
]
