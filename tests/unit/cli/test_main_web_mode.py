"""agent-lg web 子命令：decide_mode 分流 + main 路由到 uvicorn。"""

from __future__ import annotations

from agent_lg.cli.main import build_parser, decide_mode


def test_web_mode_detected() -> None:
    args = build_parser().parse_args(["web"])
    assert decide_mode(args) == "web"


def test_web_mode_host_port_parsed() -> None:
    args = build_parser().parse_args(["web", "--host", "0.0.0.0", "--port", "9000"])
    assert args.host == "0.0.0.0"
    assert args.port == 9000


def test_prompt_still_oneshot() -> None:
    args = build_parser().parse_args(["do something"])
    assert decide_mode(args) == "oneshot"


def test_no_prompt_still_repl() -> None:
    args = build_parser().parse_args([])
    assert decide_mode(args) == "repl"


def test_main_web_starts_uvicorn(monkeypatch) -> None:
    """main() web 分支调 uvicorn.run（stub 掉不真起服务）。"""
    import agent_lg.cli.main as m

    called: dict = {}

    def _fake_uvicorn_run(app, *, host, port, **_kw):  # noqa: ANN001
        called["host"] = host
        called["port"] = port

    monkeypatch.setattr("uvicorn.run", _fake_uvicorn_run)
    # create_app 也 stub，避免真装配 graph（需 LLM key）
    monkeypatch.setattr("agent_lg.web.app.create_app", lambda **kw: object())
    monkeypatch.setattr("sys.argv", ["agent-lg", "web", "--port", "8123"])

    m.main()
    assert called["port"] == 8123
