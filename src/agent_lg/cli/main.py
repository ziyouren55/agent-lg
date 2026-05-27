"""CLI 入口：argparse + 模式分流。

模式判定：
- 不传 prompt          → REPL
- 传任意 prompt（含 ""）→ oneshot

懒 import：oneshot/repl 各自牵 LangGraph + LangChain 依赖链，
分流后只导用得上的那个。
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Literal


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
        "--version",
        action="version",
        version=f"agent-lg {_version()}",
    )
    return parser


def decide_mode(args: argparse.Namespace) -> Literal["oneshot", "repl"]:
    """args.prompt is None → repl；其他（含 ""）→ oneshot。"""
    return "repl" if args.prompt is None else "oneshot"


def main() -> None:
    args = build_parser().parse_args()
    mode = decide_mode(args)
    try:
        if mode == "oneshot":
            from agent_lg.cli.oneshot import run_oneshot

            asyncio.run(run_oneshot(args))
        else:
            from agent_lg.cli.repl import run_repl

            asyncio.run(run_repl(args))
    except KeyboardInterrupt:
        # asyncio.run 在 SIGINT 后会把主 task 的 CancelledError 重新包成 KI
        # 抛到这里。REPL 内部已经处理了"取消当前轮"的语义，这里只负责给一个
        # 干净的退出码（130 是 Unix 下 128+SIGINT 的惯例），不再打 traceback。
        raise SystemExit(130)
