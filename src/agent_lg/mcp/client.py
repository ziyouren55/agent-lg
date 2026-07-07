"""单个 MCP server 的完整生命周期。

McpClient 是 mcp/ 子系统对 Plan B (McpManager) 唯一暴露的执行体。
Task 10:connect / list_tools / disconnect
Task 11:call_tool / status_snapshot
"""
from __future__ import annotations

import logging
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from datetime import datetime, timezone
from typing import Any, Callable

from langchain_core.tools import BaseTool

from agent_lg.errors.types import McpError, ToolError
from agent_lg.mcp.adapter import format_tool_result, mcp_tool_to_base_tool
from agent_lg.mcp.config import McpServerConfig
from agent_lg.mcp.transport import create_transport as _default_transport_factory
from agent_lg.mcp.types import McpServerStatus, ServerStateSnapshot, TransportKind

_logger = logging.getLogger(__name__)


def _default_session_factory(read, write):  # type: ignore[no-untyped-def]
    """默认 session 工厂: 用 mcp.ClientSession。

    延迟 import 避免 mcp/ 模块顶级 import 让整个模块加载贵。
    """
    from mcp import ClientSession

    return ClientSession(read, write)


class McpClient:
    """单个 MCP server 的完整生命周期。

    session_factory / transport_factory 参数用于测试注入 fake:
    - 默认走 create_transport + mcp.ClientSession
    - 测试可传 lambda 返回预设 mock
    """

    def __init__(
        self,
        name: str,
        config: McpServerConfig,
        timeout_default: int,
        *,
        session_factory: Callable[..., Any] | None = None,
        transport_factory: (
            Callable[[McpServerConfig], AbstractAsyncContextManager] | None
        ) = None,
    ) -> None:
        self._name = name
        self._config = config
        self._timeout_default = timeout_default
        self._session_factory = session_factory or _default_session_factory
        self._transport_factory = transport_factory or _default_transport_factory

        self._status: McpServerStatus = McpServerStatus.connecting
        self._error: str | None = None
        self._tools: list[BaseTool] = []
        self._started_at: datetime | None = None

        # AsyncExitStack 管理 transport CM + session CM 两层
        self._stack: AsyncExitStack | None = None
        self._session: Any | None = None

    # ---------- read-only accessors ----------

    @property
    def name(self) -> str:
        return self._name

    @property
    def config(self) -> McpServerConfig:
        return self._config

    @property
    def status(self) -> McpServerStatus:
        return self._status

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def started_at(self) -> datetime | None:
        return self._started_at

    def list_tools(self) -> list[BaseTool]:
        """返回已翻译的 BaseTool 列表。未 connected → 空。"""
        return list(self._tools)

    # ---------- lifecycle ----------

    async def connect(self) -> None:
        """建立连接、initialize、拉 tool 列表。

        任何异常 → 记 failed + error,不 raise(caller 是 Manager,
        它遍历所有 client 时不该被单个失败打断)。
        """
        if self._stack is not None:
            # Reconnect path — drain the previous stack before starting a new one.
            # disconnect() is idempotent so this is safe if the client was never connected.
            await self.disconnect()

        stack = AsyncExitStack()
        try:
            transport_cm = self._transport_factory(self._config)
            streams = await stack.enter_async_context(transport_cm)
            # streams: (read, write) 或 (read, write, get_session_id) —— 只用前两
            read_stream = streams[0]
            write_stream = streams[1]

            session = self._session_factory(read_stream, write_stream)
            self._session = await stack.enter_async_context(session)

            await self._session.initialize()

            tools_result = await self._session.list_tools()
            raw_tools = tools_result.tools
            self._tools = [
                mcp_tool_to_base_tool(
                    t, server_name=self._name, call_fn=self._call_tool_impl,
                )
                for t in raw_tools
            ]

            self._stack = stack
            self._status = McpServerStatus.connected
            self._started_at = datetime.now(tz=timezone.utc)
            self._error = None
            _logger.info(
                "mcp server %r connected with %d tools",
                self._name, len(self._tools),
            )
        except Exception as exc:  # noqa: BLE001
            self._status = McpServerStatus.failed
            self._error = str(exc)
            self._tools = []
            self._session = None
            # 尽力清理已经入栈的 CM
            try:
                await stack.aclose()
            except Exception:  # noqa: BLE001
                pass
            self._stack = None
            _logger.warning(
                "mcp server %r failed to connect: %s", self._name, exc
            )

    async def disconnect(self) -> None:
        """关闭 session + transport(SDK 内部处理 stdio 子进程)。

        无 connect 或已 disconnect → no-op。不 raise。
        """
        if self._stack is None:
            return
        try:
            await self._stack.aclose()
        except Exception as exc:  # noqa: BLE001
            _logger.warning(
                "mcp server %r disconnect error: %s", self._name, exc
            )
        finally:
            self._stack = None
            self._session = None
            self._tools = []
            # 保留 status:即便断开也让 Plan B 能读到 last-known status;
            # Manager 层若要"disconnected" 状态可以自己覆盖。

    async def _call_tool_impl(self, tool_name: str, args: dict[str, Any]) -> str:
        """给 adapter 用的回调。BaseTool ainvoke → 这里 → SDK session.call_tool。

        错误规约:
        - 未连接 → ToolError("[MCP <name>] server unavailable")
        - session.call_tool 抛 → ToolError("[MCP <name>] {exc}")
        - CallToolResult.isError=True → ToolError("[MCP <name>] {text}")
        """
        if self._session is None or self._status is not McpServerStatus.connected:
            raise ToolError(
                f"[MCP {self._name}] server unavailable (status={self._status.value})"
            )
        try:
            raw = await self._session.call_tool(tool_name, args)
        except ToolError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"[MCP {self._name}] {exc}") from exc

        text, is_error = format_tool_result(raw)
        if is_error:
            raise ToolError(f"[MCP {self._name}] {text}")
        return text

    def status_snapshot(self) -> ServerStateSnapshot:
        """给 Plan B 的 /mcp list 用的只读快照。"""
        kind_map = {
            "stdio": TransportKind.stdio,
            "http": TransportKind.http,
            "sse": TransportKind.sse,
        }
        kind = kind_map.get(self._config.type)
        if kind is None:
            raise McpError(
                f"internal: unknown transport type {self._config.type!r} "
                f"in server {self._name!r}"
            )
        return ServerStateSnapshot(
            name=self._name,
            kind=kind,
            status=self._status,
            tool_count=len(self._tools),
            error=self._error,
            started_at=self._started_at,
        )
