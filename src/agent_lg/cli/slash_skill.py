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
from agent_lg.skills.spec import SkillSpec

if TYPE_CHECKING:
    from agent_lg.cli.repl import Repl

_logger = logging.getLogger(__name__)


def build_skill_injection(spec: SkillSpec, skill_args: str | None) -> str:
    """SkillSpec + args → 注入文本（$ARGUMENTS 替换 + base_dir 前缀）。

    供 /skill <name> 与 tui /<skillname> 共用。抽自 _cmd_skill 原有逻辑，行为等价。
    """
    body = spec.body
    if skill_args:
        body = body.replace("$ARGUMENTS", skill_args)
    return f"Base directory for this skill: {spec.base_dir}\n\n{body}"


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

    injected = build_skill_injection(spec, skill_args)

    # 触发：把 injected 作为一轮用户输入喂 repl._run_turn（controller 已确认接口）。
    await _inject_and_run(repl, injected)
    return False


async def _inject_and_run(repl: "Repl", text: str) -> None:
    """把 text 作为一轮用户输入触发 run_turn。

    两种前端桥：
    - tui（AgentTuiApp）：run_turn_text 是 @work 装饰方法，同步调用返回 Worker。
      从 Textual worker（_dispatch_slash）里调时不能再 await @work（会死锁），
      直接同步 call 即可。
    - repl（Repl）：_run_turn(prompt, token) 是 2-arg 协程，直接 await。
    - 测试 fake：run_turn_text 可能是普通 async def（而非 @work 包装），
      此时需要 await；用 inspect.iscoroutinefunction 区分。

    判断依据：hasattr(ctx, "run_turn_text")——tui 专属桥方法；
    repl 没有该方法，走 _run_turn(text, token) 旧路径。
    """
    if hasattr(repl, "run_turn_text"):
        import inspect
        result = repl.run_turn_text(text)  # type: ignore[union-attr]
        # @work 方法返回 Worker（不可 await）；plain async def 返回 coroutine（需 await）。
        if inspect.iscoroutine(result):
            await result
        return

    # repl 路径：_run_turn(prompt, token) 是 2-arg 协程
    from agent_lg.runtime import CancellationToken

    # slash dispatch 时 _current_token 为 None（turn 外），新建一个与主循环对齐
    token = getattr(repl, "_current_token", None) or CancellationToken()
    await repl._run_turn(text, token)
