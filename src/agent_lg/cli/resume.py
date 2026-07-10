"""CLI resume 编排层。

三个入口:
  - resolve_by_prefix: 严格前缀匹配 thread_id,0/多命中抛 ResumeError
  - resolve_by_picker: 弹交互式 picker,用户取消或 archive 空返 None
  - resolve_latest: updated_at desc 第一条,无 session 返 None

配套工具:
  - apply_to_checkpointer: 用 aupdate_state 灌 transcript + 归零 non-transcript
  - format_resume_banner: 多行 rich 横幅字符串
  - list_sessions_command: --sessions CLI 入口,TTY 走 rich.Table,pipe 走 TSV
"""
from __future__ import annotations

import logging
from pathlib import Path

from langgraph.graph.state import CompiledStateGraph
from rich.console import Console
from rich.table import Table

from agent_lg.archive.loader import LoadedSession, load_for_resume
from agent_lg.archive.reader import list_sessions
from agent_lg.cli.format import relative_time
from agent_lg.cli.session_picker import pick_session
from agent_lg.errors import ResumeError

logger = logging.getLogger(__name__)


def resolve_by_prefix(archive_dir: Path, prefix: str) -> LoadedSession:
    """严格前缀匹配 thread_id,0/多命中抛 ResumeError。"""
    entries = list_sessions(archive_dir)
    matches = [e for e in entries if e.thread_id.startswith(prefix)]
    if not matches:
        raise ResumeError(f"no session with prefix {prefix!r}")
    if len(matches) > 1:
        ids = ", ".join(e.thread_id[:8] for e in matches[:5])
        raise ResumeError(
            f"prefix {prefix!r} ambiguous ({len(matches)} matches): {ids}..."
        )
    return load_for_resume(archive_dir, matches[0].thread_id)


async def resolve_by_picker(
    archive_dir: Path,
    console: Console,
    *,
    exclude_thread_ids: set[str] | None = None,
) -> LoadedSession | None:
    """弹 picker;空 archive 或用户取消返 None。

    exclude_thread_ids: 从列表里过滤掉的 thread_id 集合（如当前正在用的 session）。
    """
    entries = list_sessions(archive_dir)
    if exclude_thread_ids:
        entries = [e for e in entries if e.thread_id not in exclude_thread_ids]
    if not entries:
        console.print("[dim]no previous sessions found in this directory[/dim]")
        return None
    thread_id = await pick_session(entries)
    if thread_id is None:
        return None
    return load_for_resume(archive_dir, thread_id)


def resolve_latest(archive_dir: Path) -> LoadedSession | None:
    """updated_at desc 第一条;空 archive 返 None(不炸)。"""
    entries = list_sessions(archive_dir)
    if not entries:
        return None
    return load_for_resume(archive_dir, entries[0].thread_id)


async def apply_to_checkpointer(
    app: CompiledStateGraph, loaded: LoadedSession, config: dict[str, object]
) -> None:
    """把 loaded.parts 灌到 checkpointer 的 state。

    non-transcript 字段用 ReactState 默认值(0 / [])归零。**不追加 UserText**
    (resume 不是新 turn,是"接续昨天"),不用 initial_react_state。

    注意 transcript reducer 是 operator.add(state.py):空 checkpointer 上
    aupdate_state({"transcript": [...]}) 等价于 seed。若 checkpointer 里已
    有 state(未来出现二次 resume 到同一 thread 场景),行为退化为再追加一份,
    这里 caller 保证 checkpointer 是空的(REPL 启动即 build 全新 InMemorySaver)。
    """
    state: dict[str, object] = {
        "transcript": loaded.parts,
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
        "compact_events": [],
        "last_input_tokens": 0,
        "compact_failure_streak": 0,
    }
    await app.aupdate_state(config, state)


def format_resume_banner(loaded: LoadedSession) -> str:
    """多行横幅字符串,给 rich console.print 用。

    示例输出:
      ┌── Resumed session ────────────────────────────────────
      │ thread_id: abc12def  ·  47 msgs  ·  updated 3h ago
      │ title:     Phase 2A MCP 集成
      └────────────────────────────────────────────────────────
    """
    entry = loaded.index_entry
    short_id = entry.thread_id[:8]
    rel = relative_time(entry.updated_at)
    lines = [
        "[dim]┌─ Resumed session " + "─" * 40 + "[/dim]",
        f"[dim]│[/dim] [bold]{short_id}[/bold]  ·  {entry.part_count} msgs  ·  updated {rel}",
        f"[dim]│[/dim] title: {entry.title or '(untitled)'}",
        "[dim]└" + "─" * 58 + "[/dim]",
    ]
    return "\n".join(lines)


def list_sessions_command(archive_dir: Path, console: Console) -> int:
    """`--sessions` CLI 入口:打表 + 返 exit code(0 = OK)。

    TTY 走 rich.Table,pipe/redirect 走 TSV 便于脚本消费。
    """
    entries = list_sessions(archive_dir)
    if not entries:
        console.print("[dim]no sessions[/dim]")
        return 0

    if console.is_terminal:
        table = Table(title=f"Sessions in {archive_dir}", show_header=True)
        table.add_column("thread_id", style="bold")
        table.add_column("updated", style="dim")
        table.add_column("msgs", justify="right")
        table.add_column("title")
        for e in entries:
            table.add_row(
                e.thread_id[:8],
                relative_time(e.updated_at),
                str(e.part_count),
                e.title or "(untitled)",
            )
        console.print(table)
    else:
        # TSV:thread_id \t updated_at_iso \t part_count \t title
        # console.print 会把 \t 展开为空格,用 console.file.write 直接写原始字节
        for e in entries:
            line = "\t".join([
                e.thread_id,
                e.updated_at.isoformat(),
                str(e.part_count),
                e.title or "",
            ])
            console.file.write(line + "\n")
    return 0
