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
