"""斜杠命令注册表 + dispatch。

新增命令零侵入：写一个被 @_register("name") 装饰的函数即可。
命令签名：(repl: Repl) -> bool —— 返回 True 表示让 REPL 退出循环。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable
from uuid import uuid4

if TYPE_CHECKING:
    from agent_lg.cli.repl import Repl


_SlashCommand = Callable[["Repl"], bool]
_COMMANDS: dict[str, _SlashCommand] = {}
_HELP_TEXT: dict[str, str] = {}


def _register(name: str, help_text: str) -> Callable[[_SlashCommand], _SlashCommand]:
    def deco(fn: _SlashCommand) -> _SlashCommand:
        _COMMANDS[name] = fn
        _HELP_TEXT[name] = help_text
        return fn

    return deco


@_register("exit", "退出 REPL")
def _cmd_exit(repl: "Repl") -> bool:
    repl.console.print("bye")
    return True


@_register("clear", "清空对话上下文（开新 thread）")
def _cmd_clear(repl: "Repl") -> bool:
    repl.thread_id = uuid4().hex
    repl.renderer = repl.renderer_factory()
    repl.console.print("[dim]（已清空对话）[/dim]")
    return False


@_register("help", "显示可用命令列表")
def _cmd_help(repl: "Repl") -> bool:
    lines = [f"  /{name}  —— {desc}" for name, desc in _HELP_TEXT.items()]
    repl.console.print("可用命令：\n" + "\n".join(lines))
    return False


def dispatch(line: str, repl: "Repl") -> bool:
    """解析 `/name [args...]`（args 当前不用）并调用注册的命令。

    Returns:
        True 表示让 REPL run() 退出；False 表示继续下一轮输入。
    """
    parts = line[1:].strip().split()
    name = parts[0] if parts else ""
    cmd = _COMMANDS.get(name)
    if cmd is None:
        repl.console.print(f"[red]未知命令：/{name}[/red]（输入 /help 看可用命令）")
        return False
    return cmd(repl)
