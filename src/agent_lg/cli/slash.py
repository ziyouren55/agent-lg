"""斜杠命令注册表 + dispatch。

新增命令零侵入：写一个被 @_register("name", help) 装饰的函数即可。
命令签名：async (repl: Repl, args: list[str]) -> bool —— 返回 True 让 REPL 退出。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Awaitable, Callable
from uuid import uuid4

if TYPE_CHECKING:
    from agent_lg.cli.repl import Repl


_SlashCommand = Callable[["Repl", list[str]], Awaitable[bool]]
_COMMANDS: dict[str, _SlashCommand] = {}
_HELP_TEXT: dict[str, str] = {}


def _register(name: str, help_text: str) -> Callable[[_SlashCommand], _SlashCommand]:
    def deco(fn: _SlashCommand) -> _SlashCommand:
        _COMMANDS[name] = fn
        _HELP_TEXT[name] = help_text
        return fn

    return deco


@_register("exit", "退出 REPL")
async def _cmd_exit(repl: "Repl", args: list[str]) -> bool:
    repl.console.print("bye")
    return True


@_register("clear", "清空对话上下文（开新 thread）")
async def _cmd_clear(repl: "Repl", args: list[str]) -> bool:
    repl.thread_id = uuid4().hex
    repl.renderer = repl.renderer_factory()
    repl.console.print("[dim]（已清空对话）[/dim]")
    return False


@_register("help", "显示可用命令列表")
async def _cmd_help(repl: "Repl", args: list[str]) -> bool:
    lines = [f"  /{name}  —— {desc}" for name, desc in _HELP_TEXT.items()]
    repl.console.print("可用命令：\n" + "\n".join(lines))
    return False


@_register("debug", "切换调试模式（展开 thinking 等内部细节）；用法：/debug [on|off]")
async def _cmd_debug(repl: "Repl", args: list[str]) -> bool:
    if not hasattr(repl.renderer, "debug"):
        repl.console.print("[yellow]当前 renderer 不支持 debug 切换[/yellow]")
        return False

    arg = args[0].lower() if args else ""
    if arg == "on":
        new_value = True
    elif arg == "off":
        new_value = False
    elif arg == "":
        new_value = not repl.renderer.debug
    else:
        repl.console.print(
            f"[red]/debug 参数无效：{arg}[/red]（用法：/debug [on|off]）"
        )
        return False

    repl.renderer.debug = new_value
    repl.console.print(
        f"[dim]（debug = {'on' if new_value else 'off'}）[/dim]"
    )
    return False


@_register("compact", "手动触发上下文压缩（不走图，直接调 runner）")
async def _cmd_compact(repl: "Repl", args: list[str]) -> bool:
    await repl._run_compact_now()
    return True


async def dispatch(line: str, repl: "Repl") -> bool:
    """解析 `/name [args...]` 并调用注册的命令。

    Returns:
        True 表示让 REPL run() 退出；False 表示继续下一轮输入。
    """
    parts = line[1:].strip().split()
    name = parts[0] if parts else ""
    args = parts[1:]
    cmd = _COMMANDS.get(name)
    if cmd is None:
        repl.console.print(f"[red]未知命令：/{name}[/red]（输入 /help 看可用命令）")
        return False
    return await cmd(repl, args)

