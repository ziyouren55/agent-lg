"""FastAPI 工厂（照 build_react_graph 工厂模式，不在 import 时建 graph）。"""

from __future__ import annotations

import asyncio
import logging

from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.archive.paths import resolve_archive_dir
from agent_lg.config.settings import Settings, get_settings
from agent_lg.graphs import build_react_graph
from agent_lg.llm import create_chat_model
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.cli.subagent_assembly import assemble_subagent_tool
from agent_lg.tools.assembly import assemble_tools
from agent_lg.web.deps import WebState
from agent_lg.web.routes import router

_logger = logging.getLogger(__name__)


def create_app(*, settings: Settings | None = None, mount_static: bool = True) -> FastAPI:
    """构造 FastAPI app。mount_static=True 时挂 frontend/dist（Task 8 补）。"""
    settings = settings or get_settings()
    llm = create_chat_model()

    # assemble_tools 是 async；create_app 是同步工厂，用 asyncio.run 起临时 loop
    # 装配工具（工厂在 uvicorn/TestClient 的 loop 之外被同步调用）
    # 一版 web 用内置工具（不接 MCP，YAGNI；接 MCP 是 Future Work）
    tools, _registry = asyncio.run(
        assemble_tools(settings=settings, mcp_manager=None)
    )
    # 装配 spawn_subagent(与 CLI repl.py 同款契约):main_tools 不含 spawn_subagent,
    # assemble_subagent_tool 追加它。默认子 tools 不含 spawn_subagent → 递归层数=1。
    tools_for_main_agent = assemble_subagent_tool(
        settings, tools, llm, timeout=settings.subagent_timeout_default_sec
    )

    graph = build_react_graph(
        llm=llm,
        tools=tools_for_main_agent,
        checkpointer=InMemorySaver(serde=make_repl_serde()),
    )

    app = FastAPI(title="agent-lg web")
    app.state.web = WebState(
        app=graph,
        archive_dir=resolve_archive_dir(settings),
        settings=settings,
    )
    app.include_router(router)
    # mount_static=True 时若 frontend/dist 存在，挂静态文件 + SPA fallback（Task 8）
    if mount_static:
        from pathlib import Path

        from fastapi.responses import FileResponse
        from fastapi.staticfiles import StaticFiles

        # 路径层级：app.py → parents[0]=web, [1]=agent_lg, [2]=src, [3]=仓库根
        dist = Path(__file__).resolve().parents[3] / "frontend" / "dist"
        if dist.is_dir():
            app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

            @app.get("/{full_path:path}")
            async def spa_fallback(full_path: str) -> FileResponse:  # noqa: ARG001
                # SPA 路由 fallback：非 /api 路径一律返 index.html（spec §8 风险 5）
                # /api/* 已被 router 先注册，FastAPI 按注册顺序匹配，此处不会截 /api
                if full_path.startswith("api"):
                    from fastapi import HTTPException
                    raise HTTPException(status_code=404)
                return FileResponse(dist / "index.html")

    return app
