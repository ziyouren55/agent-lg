"""RAG 检索端点:POST /api/rag/search。

独立于 chat 链路——不 import web/routes.py、graphs/、mcp/、agents/。
只消费 RAG core 的 search()。错误映射成 HTTP 状态码让前端可见(不白屏)。
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from agent_lg.rag.search import search
from agent_lg.rag.store import MetadataFilter

router = APIRouter(prefix="/api/rag")


class RagSearchRequest(BaseModel):
    query: str
    top_k: int | None = None  # None → 走 RagSettings.top_k 默认
    source_prefix: str | None = None
    section_prefix: str | None = None


class RagSearchHit(BaseModel):
    source: str
    section: str
    text: str
    score: float


class RagSearchResponse(BaseModel):
    query: str
    hits: list[RagSearchHit]


@router.post("/search", response_model=RagSearchResponse)
async def rag_search(req: RagSearchRequest) -> RagSearchResponse:
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")
    where = MetadataFilter(
        source_prefix=req.source_prefix, section_prefix=req.section_prefix
    )
    try:
        chunks = search(query, top_k=req.top_k, where=where)
    except Exception as exc:  # RAG 未就绪/索引缺失/embedding 端点错 → 让前端看见
        raise HTTPException(status_code=503, detail=f"RAG 检索失败: {exc}") from exc
    hits = [
        RagSearchHit(
            source=c.source, section=c.section, text=c.text, score=c.score
        )
        for c in chunks
    ]
    return RagSearchResponse(query=query, hits=hits)
