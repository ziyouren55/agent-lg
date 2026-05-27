"""argparse 解析 + decide_mode 行为测试。
不测 main() 入口分流（那是把 oneshot/repl 串起来的事，由各自测试覆盖）。
"""

from __future__ import annotations

import pytest

from agent_lg.cli import main as main_mod
from agent_lg.cli.main import build_parser, decide_mode


def test_build_parser_accepts_no_args() -> None:
    args = build_parser().parse_args([])
    assert args.prompt is None


def test_build_parser_accepts_prompt() -> None:
    args = build_parser().parse_args(["hello"])
    assert args.prompt == "hello"


def test_decide_mode_no_prompt_is_repl() -> None:
    args = build_parser().parse_args([])
    assert decide_mode(args) == "repl"


def test_decide_mode_empty_prompt_is_oneshot() -> None:
    """关键边界：空字符串是显式传值，按 oneshot 处理（不归 REPL）。"""
    args = build_parser().parse_args([""])
    assert decide_mode(args) == "oneshot"


def test_main_translates_keyboard_interrupt_to_exit_130(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """asyncio.run 把 SIGINT 包成 KeyboardInterrupt 抛出，main 必须接住，
    转成退出码 130（Unix 128+SIGINT 惯例），而不是让 traceback 砸到终端。
    """
    monkeypatch.setattr("sys.argv", ["agent-lg"])

    def fake_asyncio_run(coro: object) -> None:
        # 关掉协程，否则 pytest 抱怨 "coroutine was never awaited"
        if hasattr(coro, "close"):
            coro.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(main_mod.asyncio, "run", fake_asyncio_run)

    with pytest.raises(SystemExit) as exc_info:
        main_mod.main()
    assert exc_info.value.code == 130
