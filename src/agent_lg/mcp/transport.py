"""MCP transport 工厂。按 config.type 分派到 SDK 的三种 client。

三种 transport 都由官方 SDK 提供 async context manager,__aenter__ 返回
stream 元组给 ClientSession 用。我们不自己实现 transport,只做分派 + 参数
装配。

SDK 签名(inspected from mcp package):
  stdio_client(server: StdioServerParameters, errlog=stderr)
  streamablehttp_client(url: str, headers: dict | None = None, ...)
  sse_client(url: str, headers: dict | None = None, ...)
"""
from __future__ import annotations

from contextlib import AbstractAsyncContextManager

from mcp import StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from agent_lg.errors.types import McpError
from agent_lg.mcp.config import (
    HttpServerConfig,
    McpServerConfig,
    SseServerConfig,
    StdioServerConfig,
)


def create_transport(config: McpServerConfig) -> AbstractAsyncContextManager:
    """按 config.type 建 SDK transport,返回 async context manager。

    调用方 `async with create_transport(cfg) as streams:`
    - stdio / sse: streams 是 (read, write) 二元组
    - http:        streams 是 (read, write, get_session_id) 三元组

    ClientSession 只需要前两个 stream,多余元素调用方忽略即可。
    """
    if isinstance(config, StdioServerConfig):
        # env semantics (SDK StdioServerParameters):
        #   None  → inherit agent-lg parent-process env (default; most npx wrappers need PATH)
        #   {}    → empty env (almost never desired)
        #   dict  → explicit env (overrides parent-process env)
        # Pydantic default_factory=dict → {}, which means "please inherit"; treat {} as None.
        # There is no UI path that intentionally constructs an empty-env stdio server today.
        resolved_env = dict(config.env) if config.env else None
        params = StdioServerParameters(
            command=config.command,
            args=list(config.args),
            env=resolved_env,
        )
        return stdio_client(params)
    if isinstance(config, HttpServerConfig):
        return streamablehttp_client(config.url, headers=dict(config.headers))
    if isinstance(config, SseServerConfig):
        return sse_client(config.url, headers=dict(config.headers))
    raise McpError(
        f"unknown transport type {getattr(config, 'type', '<no type>')!r}"
    )
