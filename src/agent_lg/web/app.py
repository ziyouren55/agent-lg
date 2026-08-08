"""FastAPI 工厂（照 build_react_graph 工厂模式，不在 import 时建 graph）。"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.archive.paths import resolve_archive_dir
from agent_lg.archive.store import JsonlSessionStore, NullSessionStore
from agent_lg.runtime.subagent_assembly import assemble_subagent_tool
from agent_lg.config.settings import Settings, get_settings
from agent_lg.graphs import build_react_graph
from agent_lg.llm import create_chat_model
from agent_lg.media.blob import FileBlobStore
from agent_lg.mcp import McpManager
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.tools.assembly import assemble_tools
from agent_lg.web.deps import WebState
from agent_lg.web.routes import router

_logger = logging.getLogger(__name__)


def create_app(
    *,
    settings: Settings | None = None,
    mount_static: bool = True,
    static_dir: "Path | None" = None,
) -> FastAPI:
    """构造 FastAPI app。MCP + graph 装配在 lifespan（uvicorn 真 loop）内做。

    static_dir: 静态资源目录。None 时默认用仓库内 `frontend/dist`(prod 布局)；
        测试可注入临时目录,真实验证 static 挂载 + SPA fallback 分支(否则 dist
        不存在时该分支被静默跳过,契约无从验证)。仅当 mount_static=True 且该目录
        存在时才挂载。
    """
    settings = settings or get_settings()
    llm = create_chat_model()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 在 uvicorn 真 loop 内，MCP 连接全程绑这一个 lifespan task。
        # （create_app 的同步临时 loop 不能建 MCP 连接——loop 关则 anyio scope 悬空。）
        mcp_manager: McpManager | None = None
        if getattr(settings, "mcp_enabled", False):
            mcp_manager = McpManager(settings=settings, cli_config_path=None)
            await mcp_manager.start()  # 形态①：每 client 起 _lifecycle task
        try:
            # start-before-assemble（同 CLI Option A）：MCP 连好才拉工具
            blob_store = FileBlobStore(resolve_archive_dir(settings))
            tools, _registry, _skill_registry = await assemble_tools(
                settings=settings, blob_store=blob_store, mcp_manager=mcp_manager
            )
            tools_for_main = assemble_subagent_tool(
                settings, tools, llm, timeout=settings.subagent_timeout_default_sec
            )
            graph = build_react_graph(
                llm=llm,
                tools=tools_for_main,
                checkpointer=InMemorySaver(serde=make_repl_serde()),
                blob_store=blob_store,
            )
            session_store = (
                JsonlSessionStore(resolve_archive_dir(settings))
                if settings.archive_enabled
                else NullSessionStore()
            )
            app.state.web = WebState(
                app=graph,
                blob_store=blob_store,
                session_store=session_store,
                settings=settings,
                tool_names=[t.name for t in tools_for_main],  # 测试/可观测用
            )
            yield  # app 运行期，turn 复用 graph 里的 MCP 工具
        finally:
            if mcp_manager is not None:
                await mcp_manager.stop()  # 形态①：enter/exit 同 task，无需 shield

    app = FastAPI(title="agent-lg web", lifespan=lifespan)
    app.include_router(router)
    # mount_static=True 时若静态目录存在，挂静态文件 + SPA fallback（Task 8）
    if mount_static:
        from fastapi.responses import FileResponse
        from fastapi.staticfiles import StaticFiles

        # 路径层级：app.py → parents[0]=web, [1]=agent_lg, [2]=src, [3]=仓库根
        dist = static_dir or (Path(__file__).resolve().parents[3] / "frontend" / "dist")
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
