"""单个 MCP server 的完整生命周期。

McpClient 是 mcp/ 子系统对 Plan B (McpManager) 唯一暴露的执行体。
Task 10:connect / list_tools / disconnect
Task 11:call_tool / status_snapshot
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from langchain_core.tools import BaseTool

from agent_lg.errors.types import McpError, ToolError
from agent_lg.mcp.adapter import format_tool_result, mcp_tool_to_base_tool
from agent_lg.mcp.config import HttpServerConfig, McpServerConfig, SseServerConfig
from agent_lg.mcp.reconnect import reconnect_with_backoff
from agent_lg.mcp.transport import create_transport as _default_transport_factory
from agent_lg.mcp.types import McpServerStatus, ServerStateSnapshot, TransportKind

_logger = logging.getLogger(__name__)


def _default_session_factory(read, write, list_roots_callback=None):  # type: ignore[no-untyped-def]
    """默认 session 工厂: 用 mcp.ClientSession。

    延迟 import 避免 mcp/ 模块顶级 import 让整个模块加载贵。

    session_factory contract:
      (read_stream, write_stream, *, list_roots_callback=None) → session
    Default (mcp.ClientSession) accepts this signature; FakeSession
    in tests ignores list_roots_callback and uses set_roots_handler
    for verification.
    """
    from mcp import ClientSession

    kwargs = {}
    if list_roots_callback is not None:
        kwargs["list_roots_callback"] = list_roots_callback
    return ClientSession(read, write, **kwargs)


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
        reconnect_sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._name = name
        self._config = config
        self._timeout_default = timeout_default
        self._session_factory = session_factory or _default_session_factory
        self._transport_factory = transport_factory or _default_transport_factory
        # Test-injectable sleep function for reconnect backoff; None → asyncio.sleep
        self._reconnect_sleep_fn = reconnect_sleep_fn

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

    async def _try_connect_once(self) -> None:
        """单次连接尝试。成功 → 设置 _stack / _session / _tools / 状态。

        失败 → 抛异常给 caller(reconnect_with_backoff 或 connect 本身)。
        异常不在此处吞咽。
        """
        stack = AsyncExitStack()
        try:
            transport_cm = self._transport_factory(self._config)
            streams = await stack.enter_async_context(transport_cm)
            # streams: (read, write) 或 (read, write, get_session_id) —— 只用前两
            read_stream = streams[0]
            write_stream = streams[1]

            # Build the SDK-shaped list_roots_callback for real ClientSession.
            # This is the production wiring path (mcp.ClientSession accepts
            # list_roots_callback at __init__ time, not post-construction).
            list_roots_callback = self._build_roots_callback()

            session = self._session_factory(
                read_stream, write_stream,
                list_roots_callback=list_roots_callback,
            )
            self._session = await stack.enter_async_context(session)

            # Keep the FakeSession-compatible post-construction path too —
            # it's what the tests exercise via set_roots_handler.
            self._register_roots_handler(self._session)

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
        except Exception:
            # 尽力清理已入栈的 CM,异常向上抛
            try:
                await stack.aclose()
            except Exception:  # noqa: BLE001
                pass
            raise

    def _build_roots_callback(self):  # type: ignore[return]
        """Return an async callable matching the SDK's list_roots_callback signature.

        Protocol: async (context: RequestContext) -> ListRootsResult | ErrorData.
        根目录集合:cwd(符号链接解析后的真实路径)+ stdio server args 里的绝对路径。

        注意:cwd 用 resolve() 取真实路径,避免 macOS 上 /var/folders 符号链接
        引起路径不匹配(Node.js fs.realpath 存 allowed dirs,但 path.resolve 不
        解析链接,导致检查失败)。

        Import `Root` and `ListRootsResult` lazily to tolerate SDK versions that
        expose them under different names or not at all.  If import fails, return
        None so _default_session_factory drops the parameter and behavior falls back
        to the FakeSession post-construction path (test only).
        """
        try:
            from mcp.types import ListRootsResult, Root
        except ImportError:
            return None

        from agent_lg.mcp.config import StdioServerConfig as _StdioServerConfig

        # cwd 用 resolve() 取真实路径(避免 macOS 符号链接问题)
        cwd_real = str(Path.cwd().resolve())
        uris: list[tuple[str, str]] = [(f"file://{cwd_real}", "workspace")]

        # stdio server: 将 args 里的绝对路径追加为额外 root
        # 典型场景: npx @modelcontextprotocol/server-filesystem /some/dir
        if isinstance(self._config, _StdioServerConfig):
            for arg in self._config.args:
                if arg.startswith("/") and arg != cwd_real:
                    uris.append((f"file://{arg}", Path(arg).name))

        roots = [Root(uri=uri, name=name) for uri, name in uris]

        async def _cb(_context: Any) -> Any:
            return ListRootsResult(roots=roots)

        return _cb

    def _register_roots_handler(self, session: Any) -> None:
        """向 session 注册 roots/list handler (post-construction path)。

        mcp.ClientSession does NOT expose set_roots_handler post-construction;
        roots are wired via list_roots_callback in _default_session_factory.
        This method handles the FakeSession / legacy test path only:
        - If the session has set_roots_handler → call it (FakeSession test path).
        - If the session has register_roots_handler → call it (legacy).
        - Otherwise → log debug (real SDK: already wired at construction time).
        """
        cwd_uri = f"file://{Path.cwd()}"

        def _roots_handler() -> list[str]:
            return [cwd_uri]

        if hasattr(session, "set_roots_handler"):
            session.set_roots_handler(_roots_handler)
        elif hasattr(session, "register_roots_handler"):
            session.register_roots_handler(_roots_handler)
        else:
            _logger.debug(
                "mcp server %r: session doesn't expose roots handler API "
                "(set_roots_handler / register_roots_handler not found); "
                "roots registration skipped",
                self._name,
            )

    async def connect(self) -> None:
        """建立连接、initialize、拉 tool 列表。

        - reconnect-safety 守护:如已有 _stack,先 disconnect 排空
        - stdio: 单次尝试,失败即 failed(子进程死了重连意义不大)
        - remote(http/sse): reconnect_with_backoff 3 次(1s/2s/4s)
        - 所有异常 → 记 failed + error,不 raise(caller 是 Manager,
          它遍历所有 client 时不该被单个失败打断)
        """
        if self._stack is not None:
            # Reconnect path — drain the previous stack before starting a new one.
            await self.disconnect()

        is_remote = isinstance(self._config, (HttpServerConfig, SseServerConfig))

        if is_remote:
            sleep_fn = self._reconnect_sleep_fn or asyncio.sleep
            ok = await reconnect_with_backoff(
                self._try_connect_once,
                delays_sec=[1.0, 2.0, 4.0],
                sleep_fn=sleep_fn,
            )
            if not ok:
                # backoff 已用尽;每次失败已在 reconnect_with_backoff 里 warning 过
                self._status = McpServerStatus.failed
                self._error = "connection failed after retries"
                self._tools = []
                self._session = None
                self._stack = None
                _logger.warning(
                    "mcp server %r failed to connect after backoff", self._name,
                )
                return
        else:
            # stdio: 单次尝试
            try:
                await self._try_connect_once()
            except Exception as exc:  # noqa: BLE001
                self._status = McpServerStatus.failed
                self._error = str(exc)
                self._tools = []
                self._session = None
                self._stack = None
                _logger.warning(
                    "mcp server %r failed to connect: %s", self._name, exc
                )
                return

        _logger.info(
            "mcp server %r connected with %d tools",
            self._name, len(self._tools),
        )

    async def disconnect(self) -> None:
        """关闭 session + transport。

        - 未连接或已 disconnect → no-op
        - connected 路径:关闭后 status 设为 disabled,让 Manager 层能区分
          "运行时被 disable"vs"failed"vs"从未 connect"。
        - failed 状态不被覆盖(由 connect() 自身维护)。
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
            # Only set disabled when transitioning from connected; do not overwrite failed.
            if self._status is McpServerStatus.connected:
                self._status = McpServerStatus.disabled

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

