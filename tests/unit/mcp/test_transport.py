"""mcp/transport.py: create_transport 工厂分派。

不启真实 subprocess/HTTP,只断言:
- stdio config → 走 stdio_client 分支
- http config  → 走 streamablehttp_client 分支
- sse config   → 走 sse_client 分支
- 未知 type    → raise McpError

用 monkeypatch 替换 SDK 的三个 client 函数,记录它们被调用即可。
"""
from __future__ import annotations

import pytest

from agent_lg.errors.types import McpError
from agent_lg.mcp.config import (
    HttpServerConfig,
    SseServerConfig,
    StdioServerConfig,
)
from agent_lg.mcp.transport import create_transport


class _FakeCM:
    """假的 async context manager,记录 __aenter__/__aexit__ 调用。"""
    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.entered = False
        self.exited = False

    async def __aenter__(self):
        self.entered = True
        return ("read", "write", self.tag)

    async def __aexit__(self, *exc):
        self.exited = True
        return False


def test_create_transport_stdio_uses_stdio_client(monkeypatch: pytest.MonkeyPatch) -> None:
    called_args: dict = {}

    def fake_stdio_client(params):
        called_args["params"] = params
        return _FakeCM("stdio")

    # 替换掉 transport 模块内部引用的 stdio_client
    monkeypatch.setattr("agent_lg.mcp.transport.stdio_client", fake_stdio_client)

    cfg = StdioServerConfig(command="npx", args=["-y", "x"], env={"K": "v"})
    cm = create_transport(cfg)
    assert isinstance(cm, _FakeCM)
    assert cm.tag == "stdio"
    # 断言参数传递正确
    params = called_args["params"]
    # SDK 的 StdioServerParameters 是 pydantic 模型;不同版本字段名可能是
    # command/args/env,查关键字段存在即可
    assert getattr(params, "command", None) == "npx"
    assert getattr(params, "args", None) == ["-y", "x"]


def test_create_transport_http_uses_streamablehttp_client(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_http(url, headers=None):
        captured["url"] = url
        captured["headers"] = headers
        return _FakeCM("http")

    monkeypatch.setattr("agent_lg.mcp.transport.streamablehttp_client", fake_http)

    cfg = HttpServerConfig(url="https://a.example/mcp", headers={"X-Auth": "t"})
    cm = create_transport(cfg)
    assert isinstance(cm, _FakeCM)
    assert cm.tag == "http"
    assert captured["url"] == "https://a.example/mcp"
    assert captured["headers"] == {"X-Auth": "t"}


def test_create_transport_sse_uses_sse_client(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_sse(url, headers=None):
        captured["url"] = url
        captured["headers"] = headers
        return _FakeCM("sse")

    monkeypatch.setattr("agent_lg.mcp.transport.sse_client", fake_sse)

    cfg = SseServerConfig(url="https://b.example/sse", headers={})
    cm = create_transport(cfg)
    assert isinstance(cm, _FakeCM)
    assert cm.tag == "sse"
    assert captured["url"] == "https://b.example/sse"


def test_create_transport_unknown_type_raises() -> None:
    """一个绕过 pydantic discriminator 的伪 config 会撞到 else 分支。"""
    class Fake:
        type = "websocket"

    with pytest.raises(McpError):
        create_transport(Fake())  # type: ignore[arg-type]
