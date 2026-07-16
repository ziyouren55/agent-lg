"""RAG 检索独立 FastAPI app。

刻意与 chat 壳(web/app.py)分开:不 build graph、不连 MCP、不装 subagent。
起得快,排查 RAG 零 agent 干扰。只挂 /api/rag/* + 可选静态(rag.html)。

未来合并进主 web 壳:把 rag_routes.router include 进 create_app 即可。
未来拆独立仓库:本 app 自带入口,零 agent import,直接搬。
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from agent_lg.web.rag_routes import router


def create_rag_app(
    *,
    mount_static: bool = True,
    static_dir: "Path | None" = None,
) -> FastAPI:
    """构造 RAG 检索 app。无 lifespan MCP/graph 装配(与 chat 壳的关键差异)。

    static_dir: 静态资源目录。None → 仓库内 frontend/dist。SPA fallback 服 rag.html
        (RAG 页,非 chat 的 index.html)。仅 mount_static=True 且目录存在时挂载。
    """
    app = FastAPI(title="agent-lg rag-web")
    app.include_router(router)

    if mount_static:
        from fastapi.responses import FileResponse
        from fastapi.staticfiles import StaticFiles

        # app.py 同款路径层级:parents[3] = 仓库根
        dist = static_dir or (Path(__file__).resolve().parents[3] / "frontend" / "dist")
        if dist.is_dir():
            app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

            @app.get("/{full_path:path}")
            async def spa_fallback(full_path: str) -> FileResponse:  # noqa: ARG001
                if full_path.startswith("api"):
                    from fastapi import HTTPException
                    raise HTTPException(status_code=404)
                return FileResponse(dist / "rag.html")

    return app
