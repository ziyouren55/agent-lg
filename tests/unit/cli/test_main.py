"""argparse 解析 + decide_mode 行为测试。
不测 main() 入口分流（那是把 oneshot/repl 串起来的事，由各自测试覆盖）。
"""

from __future__ import annotations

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


def test_parser_accepts_no_mcp() -> None:
    parser = build_parser()
    args = parser.parse_args(["--no-mcp"])
    assert args.no_mcp is True


def test_parser_accepts_mcp_config() -> None:
    from pathlib import Path

    parser = build_parser()
    args = parser.parse_args(["--mcp-config", "/tmp/x.json"])
    assert args.mcp_config == Path("/tmp/x.json")


def test_parser_accepts_mcp_debug() -> None:
    parser = build_parser()
    args = parser.parse_args(["--mcp-debug"])
    assert args.mcp_debug is True


def test_parser_default_no_mcp_false() -> None:
    parser = build_parser()
    args = parser.parse_args([])
    assert args.no_mcp is False
    assert args.mcp_config is None
    assert args.mcp_debug is False


def test_resume_flag_empty_arg() -> None:
    """--resume 无参数 → args.resume == ""(触发 picker)。"""
    parser = build_parser()
    args = parser.parse_args(["--resume"])
    assert args.resume == ""


def test_resume_flag_with_prefix() -> None:
    """--resume abc → args.resume == "abc"(精确匹配)。"""
    parser = build_parser()
    args = parser.parse_args(["--resume", "abc"])
    assert args.resume == "abc"


def test_resume_flag_absent() -> None:
    """无 flag → args.resume is None(非 resume 场景)。"""
    parser = build_parser()
    args = parser.parse_args([])
    assert args.resume is None


def test_continue_flag() -> None:
    """-c → args.continue_last = True。"""
    parser = build_parser()
    args = parser.parse_args(["-c"])
    assert args.continue_last is True

    args2 = parser.parse_args(["--continue"])
    assert args2.continue_last is True


def test_sessions_flag() -> None:
    parser = build_parser()
    args = parser.parse_args(["--sessions"])
    assert args.sessions is True


def test_decide_mode_sessions() -> None:
    """--sessions 走独立 mode,不进 oneshot/repl。"""
    parser = build_parser()
    args = parser.parse_args(["--sessions"])
    assert decide_mode(args) == "list_sessions"


def test_decide_mode_resume_still_repl() -> None:
    """--resume 仍走 repl mode(REPL 内部处理 resume flow)。"""
    parser = build_parser()
    args = parser.parse_args(["--resume"])
    assert decide_mode(args) == "repl"


def test_decide_mode_continue_still_repl() -> None:
    parser = build_parser()
    args = parser.parse_args(["-c"])
    assert decide_mode(args) == "repl"


def test_decide_mode_tui() -> None:
    args = build_parser().parse_args(["tui"])
    assert decide_mode(args) == "tui"


def test_decide_mode_repl_still_default() -> None:
    args = build_parser().parse_args([])
    assert decide_mode(args) == "repl"
