"""SkillRegistry 单元测。"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.skills.registry import SkillRegistry
from agent_lg.skills.spec import SkillSpec


def _spec(name: str) -> SkillSpec:
    return SkillSpec(name=name, description=f"desc-{name}", body="b", base_dir=Path("/tmp"))


def test_register_and_get() -> None:
    reg = SkillRegistry()
    reg.register(_spec("a"))
    assert reg.get("a").description == "desc-a"
    assert len(reg) == 1


def test_get_unknown_raises_with_available() -> None:
    reg = SkillRegistry()
    reg.register(_spec("a"))
    with pytest.raises(ValueError) as ei:
        reg.get("nope")
    assert "a" in str(ei.value)


def test_duplicate_register_first_wins() -> None:
    reg = SkillRegistry()
    reg.register(_spec("a"))
    reg.register(SkillSpec(name="a", description="second", body="b", base_dir=Path("/tmp")))
    # first-wins:第二次注册被忽略,仍是第一个
    assert reg.get("a").description == "desc-a"
    assert len(reg) == 1


def test_list_specs_snapshot() -> None:
    reg = SkillRegistry()
    reg.register(_spec("a"))
    reg.register(_spec("b"))
    names = {s.name for s in reg.list_specs()}
    assert names == {"a", "b"}


def _spec_ui(name: str, *, user_invocable: bool = True) -> SkillSpec:
    return SkillSpec(name=name, description=f"{name} desc", body="B",
                     base_dir=Path("/tmp"), user_invocable=user_invocable)


def test_has_user_invocable() -> None:
    reg = SkillRegistry()
    reg.register(_spec_ui("alpha"))
    reg.register(_spec_ui("beta", user_invocable=False))
    assert reg.has_user_invocable("alpha") is True
    assert reg.has_user_invocable("beta") is False       # 存在但不可手动触发
    assert reg.has_user_invocable("nope") is False        # 不存在
