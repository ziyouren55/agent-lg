"""McpManager: 聚合多 McpClient,对外暴露单 API。

对内:遍历 load_mcp_config() 结果建 McpClient,串行 connect/disconnect。
对外:tools/mcp_source.py + cli/slash_mcp.py 唯一入口。

设计准则:
- 单个 server 连接失败不阻断其他(遵循 Plan A McpClient.connect 已做的
  "不 raise 语义";Manager 层串行 try/except 兜)。
- progress_cb 是同步回调,payload 用 dict 保持向前兼容(未来加字段不改
  签名)。
- client_factory 参数允许测试注入 TrackingClient;默认走真 McpClient。
- connect/disconnect 串行执行(非 asyncio.create_task 并行):MCP SDK 的
  stdio_client 用 anyio TaskGroup,要求同一 asyncio task 内 enter/exit
  AsyncExitStack CM。并行 create_task 会违反 anyio cancel scope 任务亲和性,
  导致 "Attempted to exit cancel scope in a different task than it was entered in"。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Protocol

from langchain_core.tools import BaseTool

from agent_lg.config.settings import Settings
from agent_lg.mcp.client import McpClient
from agent_lg.mcp.config import McpServerConfig, load_mcp_config
from agent_lg.mcp.types import McpServerStatus, ServerStateSnapshot

_logger = logging.getLogger(__name__)


# progress_cb 签名:(event_type, server_name, payload_dict)
# event_type ∈ {"start", "connected", "failed"}
# payload:
#   "start"     → {}
#   "connected" → {"tool_count": int}
#   "failed"    → {"error": str}
ProgressCallback = Callable[[str, str, dict[str, object]], None]


class _ClientFactory(Protocol):
    def __call__(
        self,
        name: str,
        config: McpServerConfig,
        timeout_default: int,
    ) -> McpClient:
        ...


def _default_client_factory(
    name: str,
    config: McpServerConfig,
    timeout_default: int,
) -> McpClient:
    return McpClient(name=name, config=config, timeout_default=timeout_default)


class McpManager:
    """聚合多个 McpClient,提供生命周期编排 + 状态查询 + 运行时开关。

    Task 1 交付:__init__ / start / stop / servers。
    Task 2+ 追加:list_tools / list_servers / reload / disable / enable / tail_logs。
    """

    def __init__(
        self,
        settings: Settings,
        cli_config_path: Path | None = None,
        *,
        client_factory: _ClientFactory | None = None,
    ) -> None:
        self._settings = settings
        self._config_path = cli_config_path
        self._client_factory = client_factory or _default_client_factory

        # 已建的 client 实例(含 enabled/disabled 状态由 client 自己维护;
        # config.enabled=False 的 server 不进这个 dict)
        self._clients: dict[str, McpClient] = {}
        # 运行时被 `/mcp disable` 的 server 名。这些 server 有 config 但不
        # 建 client;下次 reload 若还在集合里也跳过。用户重启进程后重置。
        self._disabled: set[str] = set()

    # ---------- read-only accessors ----------

    def servers(self) -> dict[str, McpClient]:
        """只读返回当前 client 字典的浅拷贝。给测试和 slash 命令用。"""
        return dict(self._clients)

    # ---------- lifecycle ----------

    async def start(self, progress_cb: ProgressCallback | None = None) -> None:
        """加载配置 + 串行连接所有 enabled 且未被运行时 disable 的 server。

        串行(而非 asyncio.gather 并行)是因为 MCP SDK 的 stdio_client 用 anyio,
        要求同一 async context manager 在同一 asyncio task 内 enter/exit。
        并行 create_task 会导致 "cancel scope in a different task" 运行时错误。

        - 单个 server connect 失败:client 内部标 failed,不 raise。
          try/except 兜底(若 TrackingClient 之类的 fake 直接 raise 也不会
          拖垮 start)。
        - progress_cb 每 server 顺序触发 start/connected/failed 事件。
        """
        configs = load_mcp_config(self._config_path)

        for name, cfg in configs.items():
            # 顶层 enabled=False:直接跳过,连 client 都不建
            if not cfg.enabled:
                continue
            if name in self._disabled:
                continue

            client = self._client_factory(
                name,
                cfg,
                self._settings.mcp_timeout_default_sec,
            )
            self._clients[name] = client

            if progress_cb is not None:
                progress_cb("start", name, {})
            try:
                await client.connect()
            except Exception as exc:
                # client.connect 本应吞 exc + 标 failed;这里是兜底
                # (TrackingClient 之类 fake 可能没走那条路径)
                _logger.warning(
                    "mcp manager: unexpected exc from %r.connect: %s",
                    name, exc,
                )
                if progress_cb is not None:
                    progress_cb("failed", name, {"error": str(exc)})
                continue

            # 用 status 判定 connected 还是 failed
            if client.status is McpServerStatus.connected:
                if progress_cb is not None:
                    progress_cb(
                        "connected", name,
                        {"tool_count": len(client.list_tools())},
                    )
            else:
                if progress_cb is not None:
                    progress_cb(
                        "failed", name,
                        {"error": getattr(client, "error", None) or "unknown"},
                    )

    async def stop(self) -> None:
        """串行 disconnect 所有 client,清空 _clients 字典。

        串行(而非 asyncio.gather 并行)是因为 MCP SDK 的 stdio_client 用 anyio,
        要求同一 async context manager 在同一 asyncio task 内 enter/exit。
        单元测试用 FakeTransportCM 逃过这个契约,但真 SDK 会抛
        "cancel scope in a different task"。

        清 _clients 让下次 start() / reload() 从干净状态开始
        (避免累积重复实例)。graceful=True(不强杀,依赖 SDK 关子进程)。
        """
        if not self._clients:
            return
        for c in list(self._clients.values()):
            try:
                await c.disconnect()
            except Exception as exc:
                _logger.warning(
                    "mcp manager: stop client error: %s", exc,
                )
        self._clients.clear()

    def list_tools(self) -> list[BaseTool]:
        """所有 connected client 的 tool 聚合。

        - failed / connecting / disabled 状态的 client 走 list_tools() 返 [],
          所以自然被过滤(依赖 Plan A McpClient.list_tools 的"未连接返空"契约)。
        - 顺序:按 self._clients 的插入顺序(等价于 configs 的迭代顺序)。
        """
        out: list[BaseTool] = []
        for client in self._clients.values():
            out.extend(client.list_tools())
        return out

    def list_servers(self) -> list[ServerStateSnapshot]:
        """所有已建 client 的 status_snapshot。

        - 只覆盖 self._clients 里的 client。运行时被 disable 的
          (在 self._disabled 但没 client 实例的)不返回,因为它们没 client
          实例 —— slash 命令要展示这些的话另外拼。
        """
        return [client.status_snapshot() for client in self._clients.values()]

    # ---------- runtime control ----------

    async def disable(self, name: str) -> None:
        """本 session 临时禁用 server。

        - 若 client 存在:disconnect + 从 _clients 移除
        - 加进 _disabled 集合,下次 start/reload 时跳过
        - 已 disabled 且无 client → no-op(幂等)
        """
        if name in self._disabled and name not in self._clients:
            return  # 已经 disable 且没有 client 实例
        client = self._clients.pop(name, None)
        self._disabled.add(name)
        if client is not None:
            try:
                await client.disconnect()
            except Exception as exc:
                _logger.warning(
                    "mcp manager: disable %r disconnect error: %s", name, exc,
                )

    async def enable(self, name: str) -> None:
        """撤销 disable。不自动 connect —— 用户需显式 reload。

        - 未 disabled → no-op(幂等)
        """
        self._disabled.discard(name)

    async def reload(self, name: str | None = None) -> None:
        """重启 server。

        - name=None:全 stop + start(全部重建)
        - name 指定:disconnect 该 client + 从配置重新建 + connect
        - name 不存在于配置 → log warning + 无动作(不抛,避免 slash 命令难用)
        """
        if name is None:
            await self.stop()
            await self.start()
            return

        # 从配置重新加载(用户可能改了 .agent-lg/mcp.json)
        configs = load_mcp_config(self._config_path)
        if name not in configs:
            _logger.warning(
                "mcp manager: reload(%r) but not found in config", name,
            )
            return

        cfg = configs[name]
        if not cfg.enabled:
            _logger.warning(
                "mcp manager: reload(%r) but enabled=False in config", name,
            )
            return
        if name in self._disabled:
            _logger.warning(
                "mcp manager: reload(%r) but runtime-disabled; call enable first",
                name,
            )
            return

        # 老 client 拆掉
        old = self._clients.pop(name, None)
        if old is not None:
            try:
                await old.disconnect()
            except Exception as exc:
                _logger.warning(
                    "mcp manager: reload old client %r disconnect error: %s",
                    name, exc,
                )

        # 新 client 建 + connect
        new_client = self._client_factory(
            name, cfg, self._settings.mcp_timeout_default_sec,
        )
        self._clients[name] = new_client
        try:
            await new_client.connect()
        except Exception as exc:
            _logger.warning(
                "mcp manager: reload %r new connect error: %s", name, exc,
            )

    def tail_logs(self, name: str, lines: int = 200) -> str:
        """读 <log_dir>/mcp/<name>.log 最后 N 行。文件不存在 → 空串。

        用 collections.deque(maxlen) 内存安全,不整个 slurp 大文件。
        跟 Plan A logs.StderrCollector.tail 用同一模式。
        """
        from collections import deque
        from pathlib import Path

        log_path = Path(self._settings.log_dir) / "mcp" / f"{name}.log"
        if not log_path.exists():
            return ""
        buf: deque[str] = deque(maxlen=lines)
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                buf.append(ln)
        return "".join(buf)
