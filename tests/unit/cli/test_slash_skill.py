"""/skill slash 单元测。"""
from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from rich.console import Console

from agent_lg.skills.registry import SkillRegistry
from agent_lg.skills.spec import SkillSpec



def _reg(*specs: SkillSpec) -> SkillRegistry:
    r = SkillRegistry()
    for s in specs:
        r.register(s)
    return r


def _spec(name: str, **kw: object) -> SkillSpec:
    return SkillSpec(
        name=name,
        description=f"用于{name}",
        body=f"# {name}\ndo it",
        base_dir=Path(f"/tmp/{name}"),
        **kw,  # type: ignore[arg-type]
    )


def _fake_repl(registry: SkillRegistry) -> SimpleNamespace:
    """最小 fake repl：有 console(捕获输出) + _skill_registry + _run_turn(AsyncMock)。"""
    buf = io.StringIO()
    ns = SimpleNamespace(
        _skill_registry=registry,
        console=Console(file=buf, force_terminal=False),
        _skill_buf=buf,
        _run_turn=AsyncMock(return_value=None),
    )
    return ns


@pytest.mark.asyncio
async def test_skill_list_no_args() -> None:
    """无参数时列出所有 user_invocable skill。"""
    from agent_lg.cli.slash_skill import _cmd_skill

    repl = _fake_repl(_reg(_spec("foo"), _spec("bar")))
    await _cmd_skill(repl, [])  # type: ignore[arg-type]
    out = repl._skill_buf.getvalue()
    assert "foo" in out and "bar" in out


@pytest.mark.asyncio
async def test_skill_unknown_name() -> None:
    """未知 skill name 应提示错误。"""
    from agent_lg.cli.slash_skill import _cmd_skill

    repl = _fake_repl(_reg(_spec("foo")))
    await _cmd_skill(repl, ["nope"])  # type: ignore[arg-type]
    out = repl._skill_buf.getvalue()
    # 应包含 "nope" 或 unknown/未知 等提示
    assert "nope" in out or "unknown" in out.lower() or "未" in out


@pytest.mark.asyncio
async def test_skill_user_only_ok_via_slash() -> None:
    """user_invocable=True 的 user-only skill（disable_model_invocation）可经 /skill 触发。

    disable_model_invocation 只挡模型，不挡用户。
    触发后应调用 _run_turn 并传入含 body 的文本。
    """
    from agent_lg.cli.slash_skill import _cmd_skill

    repl = _fake_repl(_reg(_spec("deploy", disable_model_invocation=True)))
    await _cmd_skill(repl, ["deploy"])  # type: ignore[arg-type]

    # 应成功调用 _run_turn（不拒绝）
    repl._run_turn.assert_awaited_once()
    called_text = repl._run_turn.call_args[0][0]
    assert "# deploy" in called_text


@pytest.mark.asyncio
async def test_skill_hidden_rejected() -> None:
    """user_invocable=False → /skill 拒绝，不触发 _run_turn。"""
    from agent_lg.cli.slash_skill import _cmd_skill

    repl = _fake_repl(_reg(_spec("internal", user_invocable=False)))
    await _cmd_skill(repl, ["internal"])  # type: ignore[arg-type]
    out = repl._skill_buf.getvalue()
    # 应提示不可手动触发
    assert "internal" in out
    # 不应触发 _run_turn
    repl._run_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_skill_no_registry() -> None:
    """registry 为 None 时打提示，不崩溃。"""
    from agent_lg.cli.slash_skill import _cmd_skill

    buf = io.StringIO()
    repl = SimpleNamespace(
        _skill_registry=None,
        console=Console(file=buf, force_terminal=False),
        _run_turn=AsyncMock(return_value=None),
    )
    await _cmd_skill(repl, [])  # type: ignore[arg-type]
    out = buf.getvalue()
    # 应打出提示
    assert len(out) > 0


@pytest.mark.asyncio
async def test_skill_empty_registry() -> None:
    """registry 空时打提示，不崩溃。"""
    from agent_lg.cli.slash_skill import _cmd_skill

    repl = _fake_repl(_reg())
    await _cmd_skill(repl, [])  # type: ignore[arg-type]
    out = repl._skill_buf.getvalue()
    assert len(out) > 0


@pytest.mark.asyncio
async def test_skill_trigger_calls_run_turn_with_body() -> None:
    """触发已知 skill 时，_run_turn 被调用且传入含 body 的文本。"""
    from agent_lg.cli.slash_skill import _cmd_skill

    repl = _fake_repl(_reg(_spec("foo")))
    await _cmd_skill(repl, ["foo"])  # type: ignore[arg-type]

    repl._run_turn.assert_awaited_once()
    called_text = repl._run_turn.call_args[0][0]
    assert "# foo" in called_text
    assert "do it" in called_text


@pytest.mark.asyncio
async def test_skill_trigger_with_args_substitution() -> None:
    """带参触发时 $ARGUMENTS 应被替换。"""
    from agent_lg.cli.slash_skill import _cmd_skill

    spec = SkillSpec(
        name="greet",
        description="打招呼",
        body="say hello to $ARGUMENTS",
        base_dir=Path("/tmp/greet"),
    )
    repl = _fake_repl(_reg(spec))
    await _cmd_skill(repl, ["greet", "world"])  # type: ignore[arg-type]

    repl._run_turn.assert_awaited_once()
    called_text = repl._run_turn.call_args[0][0]
    assert "say hello to world" in called_text
    assert "$ARGUMENTS" not in called_text


@pytest.mark.asyncio
async def test_skill_list_excludes_non_user_invocable() -> None:
    """列表时 user_invocable=False 的 skill 不应出现。"""
    from agent_lg.cli.slash_skill import _cmd_skill

    repl = _fake_repl(_reg(_spec("visible"), _spec("hidden", user_invocable=False)))
    await _cmd_skill(repl, [])  # type: ignore[arg-type]
    out = repl._skill_buf.getvalue()
    assert "visible" in out
    assert "hidden" not in out


# ── build_skill_injection 纯函数测试 ────────────────────────────────────────


def _injection_spec() -> SkillSpec:
    return SkillSpec(
        name="s",
        description="d",
        body="do $ARGUMENTS now",
        base_dir=Path("/tmp/skills/s"),
        user_invocable=True,
    )


def test_injection_substitutes_arguments() -> None:
    from agent_lg.cli.slash_skill import build_skill_injection

    out = build_skill_injection(_injection_spec(), "foo bar")
    assert "do foo bar now" in out
    assert "Base directory for this skill: /tmp/skills/s" in out


def test_injection_no_args_leaves_placeholder_untouched() -> None:
    from agent_lg.cli.slash_skill import build_skill_injection

    out = build_skill_injection(_injection_spec(), None)
    assert "do $ARGUMENTS now" in out  # 无 args 不替换
