"""mcp 测试共享 fixture。

- make_mcp_tool: 造一个 mcp.types.Tool 实例,填最小字段
"""
from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def make_mcp_tool():
    """工厂 fixture: 生成一个 mcp.types.Tool 实例。

    用法:
        tool = make_mcp_tool(name="read_file", inputSchema={"type":"object", ...})
    """
    from mcp.types import Tool

    def _make(
        name: str = "echo",
        description: str = "echo tool",
        inputSchema: dict[str, Any] | None = None,
    ):
        if inputSchema is None:
            inputSchema = {
                "type": "object",
                "properties": {"msg": {"type": "string"}},
                "required": ["msg"],
            }
        return Tool(
            name=name,
            description=description,
            inputSchema=inputSchema,
        )

    return _make


class FakeSession:
    """假的 mcp.ClientSession,用来测 McpClient 生命周期。

    支持:
    - initialize()
    - list_tools() 返回预设 tool 列表
    - call_tool(name, args) 返回预设 CallToolResult (Task 11 用)
    - async context manager 协议
    - 记录调用顺序供测试断言
    - set_roots_handler(sync_callable):Plan B Task 0 Roots 注册记录
    """

    def __init__(self, tools=None, tool_result=None):
        self._tools = tools or []
        self._tool_result = tool_result
        self.initialized = False
        self.calls: list[tuple[str, dict]] = []
        # Plan B Task 0: Roots handler 注册记录。McpClient.connect 里
        # 应向 session 注册一个 handler 让 server 能问 roots/list。
        # registered_roots 在 set_roots_handler 被调后记录 URI 列表。
        self.registered_roots: list[str] | None = None

    def set_roots_handler(self, handler) -> None:  # type: ignore[no-untyped-def]
        """Stub for the SDK-style roots handler registration.

        Accepts a sync callable (per controller spec).  Calls it once immediately
        to capture the roots URIs so tests can assert on registered_roots.
        """
        result = handler()
        # result is expected to be list[str] (file:// URIs) or list[Root]-like objects
        self.registered_roots = [
            getattr(r, "uri", r) if not isinstance(r, str) else r
            for r in result
        ]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def initialize(self):
        self.initialized = True

    async def list_tools(self):
        from types import SimpleNamespace
        return SimpleNamespace(tools=list(self._tools))

    async def call_tool(self, name, args):
        self.calls.append((name, dict(args)))
        return self._tool_result


class FakeTransportCM:
    """假的 transport async context manager,返回 (read, write) tuple。"""

    def __init__(self):
        self.entered = False
        self.exited = False

    async def __aenter__(self):
        self.entered = True
        return ("read", "write")

    async def __aexit__(self, *exc):
        self.exited = True
        return False


@pytest.fixture
def fake_session_factory():
    """返回一个 factory + 一个 list 用于 test 拿到 factory 造过的 session。"""
    created: list[FakeSession] = []

    def _factory(session_arg=None, *args, **kwargs):
        # 我们的 McpClient 会传给 session_factory 什么参数由 Task 10 决定;
        # 这里接受任意签名,固定返回预设 session。
        # session_arg 可能是 (read, write) 或 read;都不用。
        session = kwargs.pop("_preset_session", None)
        if session is None:
            session = FakeSession()
        created.append(session)
        return session

    return _factory, created


class FailingInitSession:
    """transport __aenter__ 成功,但前 fail_times 次 initialize() 抛异常的 session。

    用于回归测 remote 重连路径下的 transport 泄漏:
    transport 进了 stack 但后续 initialize 失败 → 失败的 transport 应立即被关闭。
    第 fail_times+1 次 initialize 成功。
    """

    def __init__(self, tools=None, fail_times: int = 0, error_type=ConnectionError):
        self._tools = tools or []
        self._fail_times = fail_times
        self._error_type = error_type
        self._init_call_count = 0
        self.initialized = False
        self.registered_roots: list[str] | None = None

    def set_roots_handler(self, handler) -> None:  # type: ignore[no-untyped-def]
        """FakeSession 兼容接口。"""
        result = handler()
        self.registered_roots = [
            getattr(r, "uri", r) if not isinstance(r, str) else r
            for r in result
        ]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def initialize(self):
        self._init_call_count += 1
        if self._init_call_count <= self._fail_times:
            raise self._error_type(
                f"initialize failure #{self._init_call_count}"
            )
        self.initialized = True

    async def list_tools(self):
        from types import SimpleNamespace
        return SimpleNamespace(tools=list(self._tools))
