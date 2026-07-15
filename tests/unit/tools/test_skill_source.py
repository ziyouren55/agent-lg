"""skill 元工具 + SkillSource 单元测。"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.errors.types import ToolError
from agent_lg.skills.registry import SkillRegistry
from agent_lg.skills.spec import SkillSpec
from agent_lg.tools.skill_source import SkillSource, make_skill_tool

pytestmark = pytest.mark.asyncio


def _reg(*specs: SkillSpec) -> SkillRegistry:
    r = SkillRegistry()
    for s in specs:
        r.register(s)
    return r


def _spec(name: str, **kw: object) -> SkillSpec:
    return SkillSpec(
        name=name, description=f"用于{name}", body=f"# {name}\n照做\n",
        base_dir=Path(f"/tmp/skills/{name}"), **kw,  # type: ignore[arg-type]
    )


async def test_skill_tool_invoke_returns_body_with_base_dir() -> None:
    tool = make_skill_tool(_reg(_spec("foo")))
    out = await tool.ainvoke({"name": "foo"})
    assert "Base directory for this skill: /tmp/skills/foo" in out
    assert "# foo" in out


async def test_skill_tool_args_substitution() -> None:
    reg = _reg(SkillSpec(
        name="foo", description="d", body="do $ARGUMENTS now",
        base_dir=Path("/tmp/foo"),
    ))
    out = await make_skill_tool(reg).ainvoke({"name": "foo", "arguments": "X"})
    assert "do X now" in out


async def test_skill_tool_unknown_name_raises() -> None:
    tool = make_skill_tool(_reg(_spec("foo")))
    with pytest.raises(ToolError) as ei:
        await tool.ainvoke({"name": "nope"})
    assert "foo" in str(ei.value)  # available 列表含 foo


async def test_skill_tool_user_only_rejected_for_model() -> None:
    tool = make_skill_tool(_reg(_spec("secret", disable_model_invocation=True)))
    with pytest.raises(ToolError) as ei:
        await tool.ainvoke({"name": "secret"})
    assert "user-only" in str(ei.value).lower() or "user" in str(ei.value).lower()


async def test_skill_tool_description_contains_catalog() -> None:
    tool = make_skill_tool(_reg(_spec("foo"), _spec("bar")))
    assert "foo: 用于foo" in tool.description
    assert "bar: 用于bar" in tool.description


async def test_source_no_skill_returns_empty() -> None:
    src = SkillSource(registry=SkillRegistry())
    assert await src.load() == []


async def test_source_with_skill_returns_tool() -> None:
    src = SkillSource(registry=_reg(_spec("foo")))
    tools = await src.load()
    assert len(tools) == 1
    assert tools[0].name == "skill"
