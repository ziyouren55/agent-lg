"""CLI 共享工具装配:registry 构造 → 加 BuiltinSource + RagSource + McpSource + SkillSource → 分组 wrap。

oneshot 和 repl 都走这一条路径,保证装配语义单点定义。

Plan B 新增:mcp_manager 参数可选(--no-mcp / oneshot 场景可空)。
分组 wrap timeout:
- 内置 + RAG + skill 一批 wrap_tools(timeout=settings.tool_timeout_default_sec)
- MCP tool 逐个 wrap_tool,用 McpSource.get_tool_timeout(name, default=settings.mcp_timeout_default_sec)
  可查 per-server 覆盖(mcp.json 里 server.timeout 字段)。
"""

from __future__ import annotations

import logging

from langchain_core.tools import BaseTool

from agent_lg.config.settings import Settings
from agent_lg.mcp import McpManager
from agent_lg.media.blob import BlobStore
from agent_lg.skills import SkillRegistry, discover_skills
from agent_lg.tools.media_read import make_read_media_tool
from agent_lg.tools.mcp_source import McpSource
from agent_lg.tools.registry import BuiltinSource, RagSource, ToolRegistry
from agent_lg.tools.skill_source import SkillSource
from agent_lg.tools.wrap import wrap_tool, wrap_tools

_logger = logging.getLogger(__name__)


async def assemble_tools(
    settings: Settings,
    blob_store: BlobStore,
    mcp_manager: McpManager | None = None,
) -> tuple[list[BaseTool], ToolRegistry, SkillRegistry]:
    """构造 registry,挂四类 source,分组 wrap。返回 (wrapped_tools, registry, skill_registry)。

    分组 wrap 的理由:MCP tool 天然比内置慢(网络 / 浏览器 / 大 API 查询),
    默认 60s(mcp_timeout_default_sec)vs 内置 30s(tool_timeout_default_sec)。
    per-server 还可以再覆盖,极端场景用 mcp.json 里 server.timeout 字段。

    返回 registry 是为了让调用方打 banner 时能取 source count——避免把 banner
    输出耦合进装配函数(各 CLI 的 visibility 偏好不同)。
    返回 skill_registry 供 CLI /skill slash 复用(避免 CLI 层再发现一次)。

    blob_store 由 caller(cli/web 装配层)构造并注入,供 read_media_file 工具写 blob。
    """
    registry = ToolRegistry()
    registry.register(BuiltinSource())
    registry.register(RagSource())

    # McpSource(None) 时 load() 返 [];也允许显式挂 None manager 保持 3-source
    # 布局稳定(banner 显 3 sources 而不是有时 2 有时 3)。
    mcp_source = McpSource(manager=mcp_manager)
    registry.register(mcp_source)

    # skill 系统:发现磁盘 skill,挂 SkillSource(无 skill 时 load 返 [])
    skill_registry = discover_skills()
    registry.register(SkillSource(registry=skill_registry))

    # 走 registry.list_tools 收集全部原生 tool
    raw = await registry.list_tools()

    # read_media_file 需 blob_store(store bytes),是工厂产物,不能进静态 BUILTIN_TOOLS。
    # blob_store 由 caller 装配层构造并注入。
    media_tool = make_read_media_tool(blob_store)

    # 分组
    builtin_and_rag = [t for t in raw if not t.name.startswith("mcp__")]
    builtin_and_rag.append(media_tool)
    mcp_tools = [t for t in raw if t.name.startswith("mcp__")]

    # 内置 + RAG + skill 走批处理 wrap
    wrapped_builtin = wrap_tools(
        builtin_and_rag,
        timeout=settings.tool_timeout_default_sec,
    )

    # MCP 逐个 wrap,查 per-server timeout
    wrapped_mcp: list[BaseTool] = []
    for t in mcp_tools:
        timeout = mcp_source.get_tool_timeout(
            t.name,
            default=float(settings.mcp_timeout_default_sec),
        )
        wrapped_mcp.append(wrap_tool(t, timeout=timeout))

    # 拼在一起,内置在前(与 Plan A 顺序契约一致)
    return wrapped_builtin + wrapped_mcp, registry, skill_registry
