"""离线查看归档 transcript：列出所有会话 / 渲染单个会话的 Part 流。

用法：
    uv run python examples/inspect_session.py
        → 列出归档目录下的所有 thread（按 updated_at 倒序）

    uv run python examples/inspect_session.py <thread_id>
        → 用 Rich 渲染该 thread 的 Part 流

归档目录由 settings.archive_dir 决定（默认 .agent-lg/archive 在 cwd 下）。
"""
from __future__ import annotations

import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agent_lg.archive import list_sessions, load_session, resolve_archive_dir
from agent_lg.config.settings import get_settings
from agent_lg.transcript import (
    AssistantText,
    Cancelled,
    Compaction,
    StepFinish,
    StepStart,
    ToolCall,
    ToolResult,
    UserText,
)


def _list(console: Console) -> None:
    archive_dir = resolve_archive_dir(get_settings())
    entries = list_sessions(archive_dir)
    if not entries:
        console.print(f"[yellow]空：{archive_dir}[/yellow]")
        return

    table = Table(title=f"sessions @ {archive_dir}")
    table.add_column("thread_id")
    table.add_column("updated")
    table.add_column("parts")
    table.add_column("title")
    for e in entries:
        table.add_row(
            e.thread_id,
            e.updated_at.strftime("%Y-%m-%d %H:%M:%S"),
            str(e.part_count),
            e.title,
        )
    console.print(table)


def _render_part(console: Console, part) -> None:  # type: ignore[no-untyped-def]
    if isinstance(part, UserText):
        console.print(Panel(part.content, title="User", border_style="cyan"))
    elif isinstance(part, AssistantText):
        tag = "Assistant"
        if part.metadata.get("is_summary"):
            tag = "Assistant [summary]"
        console.print(Panel(part.content, title=tag, border_style="green"))
    elif isinstance(part, ToolCall):
        console.print(
            Panel(
                f"args={part.args}",
                title=f"ToolCall {part.tool_name} ({part.tool_call_id})",
                border_style="yellow",
            )
        )
    elif isinstance(part, ToolResult):
        color = "red" if part.status == "error" else "magenta"
        console.print(
            Panel(
                str(part.content),
                title=f"ToolResult {part.tool_name} [{part.status}]",
                border_style=color,
            )
        )
    elif isinstance(part, StepStart):
        console.print("[dim]── step start ──[/dim]")
    elif isinstance(part, StepFinish):
        console.print(f"[dim]── step finish ({part.reason}) ──[/dim]")
    elif isinstance(part, Cancelled):
        console.print(
            f"[red dim]── cancelled (reason={part.reason}) ──[/red dim]"
        )
    elif isinstance(part, Compaction):
        console.print(
            f"[dim italic]── compaction tail_start={part.tail_start_id} "
            f"compacted={part.compacted_count} ──[/dim italic]"
        )
    else:
        console.print(f"[red]unknown part type: {type(part).__name__}[/red]")


def _show(console: Console, thread_id: str) -> None:
    archive_dir = resolve_archive_dir(get_settings())
    try:
        transcript = load_session(archive_dir, thread_id)
    except FileNotFoundError:
        console.print(f"[red]未找到 thread: {thread_id}[/red]")
        sys.exit(1)
    console.print(f"[dim]thread={thread_id}  parts={len(transcript)}[/dim]\n")
    for p in transcript:
        _render_part(console, p)


def main() -> None:
    console = Console()
    if len(sys.argv) == 1:
        _list(console)
    else:
        _show(console, sys.argv[1])


if __name__ == "__main__":
    main()
