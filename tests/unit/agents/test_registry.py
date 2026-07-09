"""SubAgentRegistry 契约测试(Phase 2B §2.4)。"""

from __future__ import annotations

import pytest

from agent_lg.agents.registry import SubAgentRegistry
from agent_lg.agents.spec import SubAgentSpec


def _spec(name: str) -> SubAgentSpec:
    return SubAgentSpec(
        name=name,
        description=f"{name} desc",
        allowed_tools=frozenset(),
        system_prompt="",
    )


def test_registry_empty_by_default() -> None:
    r = SubAgentRegistry()
    assert len(r) == 0
    assert r.list_specs() == []


def test_registry_register_and_get() -> None:
    r = SubAgentRegistry()
    spec = _spec("researcher")
    r.register(spec)
    assert len(r) == 1
    assert r.get("researcher") is spec


def test_registry_duplicate_register_raises() -> None:
    r = SubAgentRegistry()
    r.register(_spec("researcher"))
    with pytest.raises(ValueError, match="already registered"):
        r.register(_spec("researcher"))


def test_registry_get_unknown_raises_with_available() -> None:
    r = SubAgentRegistry()
    r.register(_spec("a"))
    r.register(_spec("b"))
    with pytest.raises(ValueError, match="unknown subagent") as exc_info:
        r.get("nonexistent")
    # available list 出现在 error msg 里
    assert "'a'" in str(exc_info.value)
    assert "'b'" in str(exc_info.value)


def test_registry_list_specs_returns_list() -> None:
    r = SubAgentRegistry()
    s1 = _spec("a")
    s2 = _spec("b")
    r.register(s1)
    r.register(s2)
    specs = r.list_specs()
    assert isinstance(specs, list)
    assert set(specs) == {s1, s2}


def test_registry_list_specs_returns_copy() -> None:
    """list_specs 返回快照,外部改动不影响内部。"""
    r = SubAgentRegistry()
    r.register(_spec("a"))
    specs = r.list_specs()
    specs.clear()  # 外部改动
    assert len(r) == 1  # 内部不受影响
