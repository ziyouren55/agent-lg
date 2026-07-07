"""MCP 相关 slash 命令。

注册进 slash.py 的 _COMMANDS 全局字典 —— 一个 /mcp 命令内部再分派子命令
(reload / enable / disable / logs / (无参 = 列表))。这样 slash.py 那边只加
一个 command 而不是 5 个,顺手做"help 里显示子命令列表"。
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from rich.table import Table

from agent_lg.cli.slash import _register

if TYPE_CHECKING:
    from agent_lg.cli.repl import Repl

_logger = logging.getLogger(__name__)


_USAGE = (
    "用法: /mcp                  列 server 状态\n"
    "      /mcp reload [name]   重启全部或单个 server\n"
    "      /mcp enable <name>   撤销运行时禁用(不主动 connect)\n"
    "      /mcp disable <name>  运行时禁用(即刻 disconnect)\n"
    "      /mcp logs <name>     显示 logs/mcp/<name>.log 最后 200 行"
)


@_register("mcp", "MCP server 管理;子命令 reload/enable/disable/logs")
async def _cmd_mcp(repl: "Repl", args: list[str]) -> bool:
    """/mcp 系列子命令入口。见 _USAGE。"""
    manager = getattr(repl, "_mcp_manager", None)
    if manager is None:
        repl.console.print(
            "[yellow]MCP disabled (--no-mcp / MCP_ENABLED=false)[/yellow]"
        )
        return False

    if not args:
        _print_status_table(repl, manager)
        return False

    sub = args[0]
    rest = args[1:]

    if sub == "reload":
        name = rest[0] if rest else None
        await manager.reload(name)
        repl.console.print(
            f"[green]reloaded {name or 'all servers'}[/green]"
        )
        return False

    if sub == "enable":
        if not rest:
            repl.console.print(f"[red]usage:[/red] {_USAGE}")
            return False
        await manager.enable(rest[0])
        repl.console.print(
            f"[green]enabled {rest[0]} (call /mcp reload {rest[0]} to connect)[/green]"
        )
        return False

    if sub == "disable":
        if not rest:
            repl.console.print(f"[red]usage:[/red] {_USAGE}")
            return False
        await manager.disable(rest[0])
        repl.console.print(f"[green]disabled {rest[0]}[/green]")
        return False

    if sub == "logs":
        if not rest:
            repl.console.print(f"[red]usage:[/red] {_USAGE}")
            return False
        content = manager.tail_logs(rest[0], lines=200)
        if not content:
            repl.console.print(
                f"[dim]no logs for {rest[0]} (file logs/mcp/{rest[0]}.log missing)[/dim]"
            )
        else:
            repl.console.print(content)
        return False

    repl.console.print(f"[red]unknown subcommand '{sub}'[/red]\n{_USAGE}")
    return False


def _print_status_table(repl: "Repl", manager: object) -> None:
    """列所有 server 一行状态。"""
    snapshots = manager.list_servers()  # type: ignore[union-attr]
    if not snapshots:
        repl.console.print("[dim]No MCP servers configured or connected.[/dim]")
        return

    table = Table(title="MCP Servers")
    table.add_column("Name", style="bold")
    table.add_column("Kind")
    table.add_column("Status")
    table.add_column("Tools", justify="right")
    table.add_column("Error / Uptime")

    from datetime import datetime, timezone

    from agent_lg.mcp.types import McpServerStatus

    now = datetime.now(tz=timezone.utc)

    for snap in snapshots:
        if snap.status is McpServerStatus.connected:
            status_str = "[green]✓ connected[/green]"
            if snap.started_at is not None:
                delta = (now - snap.started_at).total_seconds()
                aux = f"up {int(delta)}s"
            else:
                aux = ""
        elif snap.status is McpServerStatus.failed:
            status_str = "[red]✗ failed[/red]"
            aux = snap.error or ""
        elif snap.status is McpServerStatus.disabled:
            status_str = "[dim]disabled[/dim]"
            aux = ""
        else:
            status_str = "[yellow]⏳ connecting[/yellow]"
            aux = ""
        table.add_row(
            snap.name, snap.kind.value, status_str, str(snap.tool_count), aux,
        )

    repl.console.print(table)
