"""SubAgentSpec 契约测试(Phase 2B §2.3)。"""

from __future__ import annotations

import pytest

from agent_lg.agents.spec import SubAgentSpec


def _make_valid_spec(**overrides: object) -> SubAgentSpec:
    """helper: 构造合法 spec,便于 override 单个字段测校验。"""
    defaults: dict[str, object] = {
        "name": "researcher",
        "description": "研究员 subagent",
        "allowed_tools": frozenset({"web_search"}),
        "system_prompt": "你是研究员",
    }
    defaults.update(overrides)
    return SubAgentSpec(**defaults)  # type: ignore[arg-type]


def test_spec_basic_construction() -> None:
    """合法字段能构造出 spec,frozen=True 语义生效。"""
    spec = _make_valid_spec()
    assert spec.name == "researcher"
    assert spec.description == "研究员 subagent"
    assert spec.allowed_tools == frozenset({"web_search"})
    assert spec.system_prompt == "你是研究员"
    assert spec.model_override is None


def test_spec_is_frozen() -> None:
    """frozen dataclass:构造后不可改字段。"""
    spec = _make_valid_spec()
    with pytest.raises(Exception):
        # frozen dataclass 抛 dataclasses.FrozenInstanceError
        spec.name = "hacker"  # type: ignore[misc]


def test_spec_name_validates_pattern() -> None:
    """name 必须满足 [a-z0-9_-]{1,32}。"""
    # 合法名
    _make_valid_spec(name="a")
    _make_valid_spec(name="researcher_v2")
    _make_valid_spec(name="a-b-c")
    _make_valid_spec(name="x" * 32)

    # 非法名 - 空
    with pytest.raises(ValueError, match="invalid subagent name"):
        _make_valid_spec(name="")
    # 非法名 - 大写
    with pytest.raises(ValueError, match="invalid subagent name"):
        _make_valid_spec(name="Researcher")
    # 非法名 - 特殊字符
    with pytest.raises(ValueError, match="invalid subagent name"):
        _make_valid_spec(name="a b")
    with pytest.raises(ValueError, match="invalid subagent name"):
        _make_valid_spec(name="a.b")
    # 非法名 - 超长
    with pytest.raises(ValueError, match="invalid subagent name"):
        _make_valid_spec(name="x" * 33)


def test_spec_allowed_tools_is_frozenset() -> None:
    """allowed_tools 必须是 frozenset(不可变),防止 spec 被外部修改。"""
    spec = _make_valid_spec(allowed_tools=frozenset({"a", "b"}))
    assert isinstance(spec.allowed_tools, frozenset)


def test_spec_model_override_optional() -> None:
    """model_override 默认 None,可选 str。"""
    spec1 = _make_valid_spec()
    assert spec1.model_override is None

    spec2 = _make_valid_spec(model_override="gpt-4o-mini")
    assert spec2.model_override == "gpt-4o-mini"
