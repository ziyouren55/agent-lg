"""CLI 共享工具装配:registry 构造 → 加 BuiltinSource + RagSource → list_tools → wrap_tools。

oneshot 和 repl 都走这一条路径,保证装配语义单点定义。banner 输出留给
调用方(oneshot 走 _logger.info,repl 走 console.print),因为各自的
visibility 偏好不同——但聚合 + 包装的逻辑是一份。

未来 MCP 来时,在这里再 register 一行即可。
"""

from __future__ import annotations

from langchain_core.tools import BaseTool

from agent_lg.config.settings import Settings
from agent_lg.tools.registry import BuiltinSource, RagSource, ToolRegistry
from agent_lg.tools.wrap import wrap_tools


async def assemble_tools(settings: Settings) -> tuple[list[BaseTool], ToolRegistry]:
    """构造 registry,挂内置 + RAG source,聚合 + 包装。返回 (wrapped_tools, registry)。

    返回 registry 是为了让调用方打 banner 时能取 source count——
    避免把 banner 输出耦合进装配函数(各 CLI 的 visibility 偏好不同)。

    RagSource 自带 _enabled() 探测——索引/凭证不齐时静默返回空,
    工具列表自然没有 doc_search,不影响其他工具。
    """
    registry = ToolRegistry()
    registry.register(BuiltinSource())
    registry.register(RagSource())
    raw = await registry.list_tools()
    tools = wrap_tools(raw, timeout=settings.tool_timeout_default_sec)
    return tools, registry
