"""skill 相关 slash 命令（照 slash_mcp.py:_register 装饰 + slash.py 末尾 import 触发）。

/skill              列 catalog（所有可手动触发的 skill）
/skill <name>       手动触发：把该 skill body 灌进当前 turn
/skill <name> args  带参触发（$ARGUMENTS 替换）
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from rich.table import Table

from agent_lg.cli.slash import _register

if TYPE_CHECKING:
    from agent_lg.cli.repl import Repl

_logger = logging.getLogger(__name__)


@_register("skill", "skill 管理；/skill 列表，/skill <name> [args] 手动触发")
async def _cmd_skill(repl: "Repl", args: list[str]) -> bool:
    """/skill 入口。见模块 docstring。"""
    registry = getattr(repl, "_skill_registry", None)
    if registry is None or len(registry) == 0:
        repl.console.print(
            "[dim]没有可用 skill（放 SKILL.md 到 .agent-lg/skills/<name>/）[/dim]"
        )
        return False

    if not args:
        # 列表：含所有 skill（手动入口可触发 user-only，但不含 user_invocable=False）
        table = Table(title="可用 skills")
        table.add_column("name")
        table.add_column("description")
        table.add_column("source")
        for spec in registry.list_specs():
            if not spec.user_invocable:
                continue
            table.add_row(spec.name, spec.description, spec.source)
        repl.console.print(table)
        return False

    name = args[0]
    skill_args = " ".join(args[1:]) if len(args) > 1 else None
    try:
        spec = registry.get(name)
    except ValueError as exc:
        repl.console.print(f"[red]{exc}[/red]")
        return False
    if not spec.user_invocable:
        repl.console.print(
            f"[red]skill {name!r} 不可手动触发（user-invocable=false）[/red]"
        )
        return False

    body = spec.body
    if skill_args:
        body = body.replace("$ARGUMENTS", skill_args)
    injected = f"Base directory for this skill: {spec.base_dir}\n\n{body}"

    # 触发：把 injected 作为一轮用户输入喂 repl._run_turn（controller 已确认接口）。
    await _inject_and_run(repl, injected)
    return False


async def _inject_and_run(repl: "Repl", text: str) -> None:
    """把 text 作为一轮用户输入触发 run_turn。

    Repl._run_turn(prompt, token) 是驱动一轮的接口（repl.py:332）。
    token 来源：主循环每轮新建 CancellationToken 赋给 self._current_token
    （repl.py:274），turn 结束后置 None（repl.py:316）。
    slash 在 turn 之外 dispatch（主循环 run 里 dispatch 之后不建 token），
    故 _current_token 此刻为 None；用 CancellationToken() 新建一个，
    与主循环每轮建 token 的方式对齐（每轮独立 token，不复用）。
    """
    from agent_lg.runtime import CancellationToken

    # slash dispatch 时 _current_token 为 None（turn 外），新建一个与主循环对齐
    token = getattr(repl, "_current_token", None) or CancellationToken()
    await repl._run_turn(text, token)
