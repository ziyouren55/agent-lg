"""CLI 入口：argparse + 模式分流。

模式判定：
- 不传 prompt          → REPL
- 传任意 prompt（含 ""）→ oneshot

懒 import：oneshot/repl 各自牵 LangGraph + LangChain 依赖链，
分流后只导用得上的那个。

Loop 管理：用 `_run_async` 自起 `new_event_loop()` 替代 `asyncio.run`。
绕开 `asyncio.run` 的 `_interrupt_count` 累加：REPL 反复 Ctrl+C 取消任务
但不退出 CLI 的语义，与 `asyncio.run` "按两次就强抛 KI 兜底"的隐含契约
冲突，自起 loop 是唯一干净的解。详见 mydocs/specs/2026-05-28-sigint-guard-design.md。
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, Literal


def _version() -> str:
    """从 importlib.metadata 取已安装版本，与 pyproject.toml 同源。

    包未安装（直接 `python -m agent_lg.cli.main` 跑）时回退占位串。
    """
    try:
        from importlib.metadata import PackageNotFoundError, version as _v

        return _v("agent-lg")
    except PackageNotFoundError:
        return "0.0.0+local"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-lg",
        description="agent_lg —— LangGraph 驱动的代码型 Agent",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="单次任务的提示语；不传则进入 REPL 模式。",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="显示 reflection 内部独白等调试面板。",
    )
    parser.add_argument(
        "--no-mcp",
        action="store_true",
        help=(
            "跳过 MCP 子系统加载(oneshot 快速启动 / 纯本地任务用)。"
            "等价 MCP_ENABLED=false。"
        ),
    )
    parser.add_argument(
        "--mcp-config",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "额外的 MCP 配置文件,覆盖 project / user 配置(层级 CLI > project > user)。"
        ),
    )
    parser.add_argument(
        "--mcp-debug",
        action="store_true",
        help=(
            "MCP 详细日志。失败时台面展开 traceback,不只是 [red]✗ name[/red] 短消息。"
        ),
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="",
        default=None,
        metavar="PREFIX",
        help="resume 上次会话:无参数弹交互式 picker;带 uuid 前缀精确匹配",
    )
    parser.add_argument(
        "-c",
        "--continue",
        dest="continue_last",
        action="store_true",
        help="resume 最近一次会话(updated_at desc 第一条)",
    )
    parser.add_argument(
        "--sessions",
        action="store_true",
        help="列出本目录所有 session 后退出(TTY 走 rich 表格,pipe 走 TSV)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"agent-lg {_version()}",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="[web / rag-web 模式] 监听地址（默认 127.0.0.1，仅本机）。",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="[web / rag-web 模式] 监听端口（默认 8000）。",
    )
    parser.add_argument(
        "--no-static",
        action="store_true",
        help="[web / rag-web 模式] 不挂 frontend/dist（纯 API，配合 vite dev）。",
    )
    return parser


def decide_mode(
    args: argparse.Namespace,
) -> Literal["oneshot", "repl", "list_sessions", "web", "rag-web", "tui"]:
    """路由:
    - prompt == "web" → web(起 FastAPI + uvicorn)
    - --sessions → list_sessions(打表 exit,不进 REPL/oneshot)
    - prompt 为 None → repl(可能带 --resume / -c)
    - 否则 → oneshot(prompt 不为 None,resume flag 忽略)

    注意:oneshot 模式**不支持 resume**(决策 #12 脚本化契约:oneshot 每次全新)。
    若同时给了 prompt 和 --resume,以 prompt 为准走 oneshot,--resume 静默忽略。
    """
    if args.prompt == "web":
        return "web"
    if args.prompt == "rag-web":
        return "rag-web"
    if args.prompt == "tui":
        return "tui"
    if args.sessions:
        return "list_sessions"
    return "repl" if args.prompt is None else "oneshot"


def _run_async(coro: Coroutine[Any, Any, Any]) -> Any:
    """自起 loop 跑 coro，替代 asyncio.run。

    与 asyncio.run 的差异：
    - 不装 Runner._on_sigint：避免 _interrupt_count 累加导致第 N 次 Ctrl+C
      从 signal handler 栈帧抛 KI 而绕过协程层 try/except
    - finally 段先把 pending tasks gather 一次再 close loop，给 cancel 出去的
      task 一次 settle 机会，避免 ResourceWarning
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        try:
            pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
            if pending:
                for t in pending:
                    t.cancel()
                loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
        finally:
            asyncio.set_event_loop(None)
            loop.close()


def main() -> None:
    args = build_parser().parse_args()
    if sys.platform == "win32":
        print(
            "[agent-lg] 警告：REPL 在 Windows 上未经测试，"
            "任务期反复 Ctrl+C 可能出 traceback。"
            "建议使用 WSL 或单次模式（agent-lg \"prompt...\"）。",
            file=sys.stderr,
        )
    mode = decide_mode(args)
    if mode == "web":
        import uvicorn

        from agent_lg.web.app import create_app

        web_app = create_app(mount_static=not args.no_static)
        uvicorn.run(web_app, host=args.host, port=args.port)
        return
    if mode == "rag-web":
        import uvicorn

        from agent_lg.web.rag_app import create_rag_app

        rag_app = create_rag_app(mount_static=not args.no_static)
        uvicorn.run(rag_app, host=args.host, port=args.port)
        return
    if mode == "tui":
        from agent_lg.tui.app import run_tui

        _run_async(run_tui(args))
        return
    if mode == "list_sessions":
        from agent_lg.cli.resume import list_sessions_command
        from agent_lg.cli.repl import _build_session_store
        from agent_lg.config import get_settings
        from rich.console import Console

        settings = get_settings()
        console = Console()
        exit_code = list_sessions_command(_build_session_store(settings), console)
        sys.exit(exit_code)
    elif mode == "oneshot":
        from agent_lg.cli.oneshot import run_oneshot

        _run_async(run_oneshot(args))
    else:
        from agent_lg.cli.repl import run_repl

        _run_async(run_repl(args))
