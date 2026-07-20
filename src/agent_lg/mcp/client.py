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

        self._session: Any | None = None
        # 形态①:连接由专属 _lifecycle task 托管,保证 anyio CM enter/exit 同 task。
        # _stack 不再由 connect/disconnect 直接持有;改由 _lifecycle 内 async with 管理。
        self._lifecycle_task: asyncio.Task[None] | None = None
        self._ready: asyncio.Event | None = None   # 连好/连失败 → set,解除 connect 阻塞
        self._stop: asyncio.Event | None = None     # disconnect set → _lifecycle 退出 with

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

    async def _enter_connection(self, stack: AsyncExitStack) -> None:
        """把 transport/session enter 进传入的 stack,拉工具列表。失败抛异常。

        每次尝试用 per-attempt 临时 stack:失败立即 aclose(不泄漏 transport);
        成功才把清理职责 pop_all() 转移进外层 lifecycle stack(disconnect 统一关)。
        aclose 全程在 _lifecycle task 内,anyio 同-task 契约不破。
        """
        attempt = AsyncExitStack()
        try:
            transport_cm = self._transport_factory(self._config)
            streams = await attempt.enter_async_context(transport_cm)
            read_stream = streams[0]
            write_stream = streams[1]
            list_roots_callback = self._build_roots_callback()
            session = self._session_factory(
                read_stream, write_stream, list_roots_callback=list_roots_callback,
            )
            self._session = await attempt.enter_async_context(session)
            self._register_roots_handler(self._session)
            await self._session.initialize()
            tools_result = await self._session.list_tools()
            self._tools = [
                mcp_tool_to_base_tool(t, server_name=self._name, call_fn=self._call_tool_impl)
                for t in tools_result.tools
            ]
        except BaseException:
            # 本次尝试失败:立即关掉这次已入栈的 transport/session(不泄漏),异常上抛。
            # BaseException 确保 CancelledError 也能触发清理,但不吞——raise 继续传播。
            await attempt.aclose()
            raise
        else:
            # 成功:把 attempt 已管理的 CM 清理职责转移进外层 lifecycle stack。
            # pop_all() 把 attempt 内所有回调迁移到新 stack 并返回该新 stack,
            # attempt 本身变空(退出本函数不会重复关)。
            # 外层 stack aclose(disconnect)时统一关闭。
            stack.push_async_callback(attempt.pop_all().aclose)

    async def _lifecycle(self) -> None:
        """连接的专属常驻 task:enter → park → exit 全在本 task,满足 anyio 同-task 契约。

        - 成功:async with 内建连接、拉工具、set ready、await stop(park)。
        - 失败:异常记 failed + error,仍 set ready(别让 connect() 卡死)。
        - stop 到来:退出 async with,__aexit__(aclose)在本 task 内跑。

        remote(http/sse)重连在本方法内做 backoff(仍本 task,契约不破);
        stdio 单次尝试(子进程死了重连意义不大,同现状)。
        """
        assert self._ready is not None and self._stop is not None
        is_remote = isinstance(self._config, (HttpServerConfig, SseServerConfig))
        stack = AsyncExitStack()
        try:
            async with stack:
                if is_remote:
                    sleep_fn = self._reconnect_sleep_fn or asyncio.sleep
                    ok = await reconnect_with_backoff(
                        lambda: self._enter_connection(stack),
                        delays_sec=[1.0, 2.0, 4.0],
                        sleep_fn=sleep_fn,
                    )
                    if not ok:
                        raise McpError("connection failed after retries")
                else:
                    await self._enter_connection(stack)  # stdio 单次,失败抛到下面 except
                # 连接建立成功
                self._status = McpServerStatus.connected
                self._started_at = datetime.now(tz=timezone.utc)
                self._error = None
                self._ready.set()          # 通知 connect():连好了
                await self._stop.wait()     # park:连接活着,turn 借 session 发请求
            # 退出 async with → aclose 在本 task,anyio 满足
        except Exception as exc:  # noqa: BLE001
            self._status = McpServerStatus.failed
            self._error = str(exc)
            self._tools = []
            self._session = None
            _logger.warning("mcp server %r lifecycle failed: %s", self._name, exc)
        finally:
            # 清理运行态(_stack 已随 async with 退出关闭)
            self._session = None
            self._tools = []
            # 正常断开:connected → disabled;failed 不覆盖(维持现状语义)
            # 仍在 connecting 说明被 cancel(超时收尾):标 failed 让调用方可见
            if self._status is McpServerStatus.connected:
                self._status = McpServerStatus.disabled
            elif self._status is McpServerStatus.connecting:
                self._status = McpServerStatus.failed
            if not self._ready.is_set():
                self._ready.set()   # 兜底:任何未 set 路径都解除 connect 阻塞

    def _build_roots_callback(self) -> Callable[[object], Awaitable[object]] | None:
        """Return an async callable matching the SDK's list_roots_callback signature.

        Protocol: async (context: RequestContext) -> ListRootsResult | ErrorData.
        Uses [file://<cwd>] as the single workspace root, matching the plan decision.

        Import `Root` and `ListRootsResult` lazily to tolerate SDK versions that
        expose them under different names or not at all. If import fails, return
        None so `_default_session_factory` drops the parameter and behavior falls
        back to the FakeSession post-construction path (test only).
        """
        try:
            from mcp.types import ListRootsResult, Root
        except ImportError:
            return None

        # cwd 用 resolve() 取真实路径,避免 macOS 上 /var/folders、/tmp 等
        # 符号链接引起路径不匹配 (Node.js fs.realpath 存 allowed dirs,但
        # path.resolve 不解析符号链接,导致 server 侧比较失败)。
        cwd_uri = f"file://{Path.cwd().resolve()}"

        async def _cb(_context: object) -> object:  # noqa: ARG001
            # _context 由 SDK 传入 (RequestContext),这里不需要用。
            del _context
            return ListRootsResult(roots=[Root(uri=cwd_uri, name="workspace")])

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
        """起 _lifecycle task,阻塞到 ready(连好或连失败)。对外行为等价原实现。"""
        if self._lifecycle_task is not None:
            await self.disconnect()   # reconnect-safety,同现状
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._status = McpServerStatus.connecting
        self._lifecycle_task = asyncio.create_task(
            self._lifecycle(), name=f"mcp-lifecycle-{self._name}"
        )
        await self._ready.wait()   # 阻塞到连好/失败,等价原 connect 的"连好才返回"

    async def disconnect(self) -> None:
        """set stop → cancel task → await join。aclose 在 _lifecycle task 内跑,不在这里。

        两步收尾策略:
        1. set _stop:让正常 park 阶段的 lifecycle 优雅退出(走完 async with __aexit__)。
        2. cancel task:若 lifecycle 卡在 SDK I/O(如 initialize() 永不返回),
           _stop.set() 无法解除阻塞;cancel() 通过 asyncio 注入 CancelledError 中断。
           两种情况都能覆盖,顺序是"先优雅后强制"。
        await 时必须同时捕 CancelledError(BaseException 子类,继承非 Exception):
        cancel 后 await 必然抛 CancelledError,disconnect 是收尾动作,被 cancel 是
        预期路径,不应往外传播。
        """
        if self._lifecycle_task is None:
            return
        if self._stop is not None:
            self._stop.set()
        await asyncio.sleep(0)          # 让 lifecycle task 有一个调度机会从 park 优雅退出
        self._lifecycle_task.cancel()   # 兜底:若卡在 SDK I/O 则强制中断
        try:
            await self._lifecycle_task   # join;__aexit__(aclose)在 task 内执行
        except asyncio.CancelledError:
            pass   # cancel 后 await 必然抛,disconnect 收尾吞掉即可
        except Exception as exc:  # noqa: BLE001
            _logger.warning("mcp server %r disconnect join error: %s", self._name, exc)
        finally:
            self._lifecycle_task = None
            self._ready = None
            self._stop = None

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

