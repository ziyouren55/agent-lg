"""MCP server 启动 banner。用 rich.live.Live 逐 server tick 显示 connect 状态。

设计要点:
- 空配置 → 完全静默(不打"No MCP servers"之类噪音,零 server 是常态)
- 失败 UX 默认收敛:banner 只打 [red]✗ name (short-msg)[/red],完整
  traceback 只进 logs/mcp/<name>.log
- debug=True → 短消息末尾加 (see logs/mcp/<name>.log) 提示

Live 底层:
- Table 3 列: icon + name + message
- progress_cb 每被调更新对应行,Live.refresh() 触发重绘
- start() 完成后 Live.stop(),保留最终表在屏幕

non-tty fallback:
- 若 console.is_terminal 为 False(如管道输出、测试 StringIO),
  改为直接 console.print 顺序输出,避免 Live 在非 tty 下静默
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from rich.console import Console
from rich.live import Live
from rich.table import Table

if TYPE_CHECKING:
    from agent_lg.mcp import McpManager

_logger = logging.getLogger(__name__)

_MAX_SHORT_MSG = 80


def _truncate(msg: str) -> str:
    """截断到 _MAX_SHORT_MSG 字符,超出部分用 '...' 替代。"""
    if len(msg) <= _MAX_SHORT_MSG:
        return msg
    return msg[: _MAX_SHORT_MSG - 3] + "..."


async def print_mcp_banner(
    console: Console,
    manager: "McpManager",
    debug: bool = False,
) -> None:
    """启动 manager 并逐 server 更新 Live 表格。

    Live 表在 manager.start() 全部返回后 stop();最终状态保留在屏幕。
    如果 start() 一个 progress_cb 都没触发(零 server 配置),函数不打任何
    输出(避免"没配 MCP"的用户看到无用面板)。

    若 console 非 tty(如测试 StringIO),降级为顺序 console.print 输出。
    """
    if console.is_terminal:
        await _print_with_live(console, manager, debug=debug)
    else:
        await _print_sequential(console, manager, debug=debug)


# ---------------------------------------------------------------------------
# tty 路径:Rich Live 逐 server tick
# ---------------------------------------------------------------------------

async def _print_with_live(
    console: Console,
    manager: "McpManager",
    debug: bool,
) -> None:
    """用 Rich Live 逐行刷新每个 server 的连接状态。"""
    # name → (icon, style, message)
    rows: dict[str, tuple[str, str, str]] = {}

    def _render_table() -> Table:
        table = Table.grid(padding=(0, 1))
        table.add_column()
        table.add_column()
        table.add_column()
        for name, (icon, style, msg) in rows.items():
            table.add_row(
                f"[{style}]{icon}[/{style}]",
                f"[{style}]{name}[/{style}]",
                msg,
            )
        return table

    with Live(
        _render_table(),
        console=console,
        refresh_per_second=10,
        transient=False,
    ) as live:
        def _cb(event: str, name: str, payload: dict[str, object]) -> None:
            _update_rows(rows, event, name, payload, debug=debug)
            live.update(_render_table())

        await manager.start(progress_cb=_cb)

        # 零 server:Live 已启动但空,stop 会留一个空 grid;
        # 用 transient=True 的效果不好——改为直接不显示最终 stop 渲染
        if not rows:
            live.update("")  # 清空,避免留空白行


# ---------------------------------------------------------------------------
# non-tty 路径:顺序 console.print(测试 / 管道)
# ---------------------------------------------------------------------------

async def _print_sequential(
    console: Console,
    manager: "McpManager",
    debug: bool,
) -> None:
    """非 tty 时,每个事件直接 console.print 一行。"""
    triggered: list[bool] = [False]  # 用 list 绕过 nonlocal 在内层函数的限制

    def _cb(event: str, name: str, payload: dict[str, object]) -> None:
        triggered[0] = True
        if event == "start":
            console.print(f"[dim]⏳ {name}[/dim]  connecting...")
        elif event == "connected":
            count = payload.get("tool_count", "?")
            console.print(f"[green]✓ {name}[/green]  {count} tools")
        elif event == "failed":
            err = str(payload.get("error", "unknown"))
            first_line = err.split("\n", 1)[0]
            short = _truncate(first_line)
            if debug:
                short = f"{short} (see logs/mcp/{name}.log)"
            console.print(f"[red]✗ {name}[/red]  {short}")

    await manager.start(progress_cb=_cb)
    # 零 server:triggered 仍为 False,静默退出


# ---------------------------------------------------------------------------
# 共享行更新逻辑
# ---------------------------------------------------------------------------

def _update_rows(
    rows: dict[str, tuple[str, str, str]],
    event: str,
    name: str,
    payload: dict[str, object],
    debug: bool,
) -> None:
    """根据 progress_cb 事件更新 rows 字典。"""
    if event == "start":
        rows[name] = ("⏳", "dim", "connecting...")
    elif event == "connected":
        count = payload.get("tool_count", "?")
        rows[name] = ("✓", "green", f"{count} tools")
    elif event == "failed":
        err = str(payload.get("error", "unknown"))
        first_line = err.split("\n", 1)[0]
        short = _truncate(first_line)
        if debug:
            short = f"{short} (see logs/mcp/{name}.log)"
        rows[name] = ("✗", "red", short)
    else:
        _logger.debug("unknown mcp banner event: %s for server %s", event, name)
