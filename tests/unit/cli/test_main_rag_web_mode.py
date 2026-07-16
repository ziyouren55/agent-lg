"""agent-lg rag-web 子命令:decide_mode 分流 + main 路由到 uvicorn(独立 rag app)。"""
from __future__ import annotations

from agent_lg.cli.main import build_parser, decide_mode


def test_rag_web_mode_detected() -> None:
    args = build_parser().parse_args(["rag-web"])
    assert decide_mode(args) == "rag-web"


def test_rag_web_host_port_parsed() -> None:
    args = build_parser().parse_args(["rag-web", "--host", "0.0.0.0", "--port", "9100"])
    assert args.host == "0.0.0.0"
    assert args.port == 9100


def test_main_rag_web_starts_uvicorn(monkeypatch) -> None:
    import agent_lg.cli.main as m

    called: dict = {}

    def _fake_uvicorn_run(app, *, host, port, **_kw):  # noqa: ANN001
        called["host"] = host
        called["port"] = port

    monkeypatch.setattr("uvicorn.run", _fake_uvicorn_run)
    monkeypatch.setattr(
        "agent_lg.web.rag_app.create_rag_app", lambda **kw: object()
    )
    monkeypatch.setattr("sys.argv", ["agent-lg", "rag-web", "--port", "8200"])

    m.main()
    assert called["port"] == 8200
