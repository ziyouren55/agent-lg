"""A 层 retrieval 评测编排:对数据集每 query 跑 search,规约命中,算指标聚合。

search_fn 可注入(测试喂 fake);默认用 rag.search。纯逻辑不注入时间/commit。
concurrency>1 时题级并发(线程池)——检索是同步 IO(embed/qdrant/LLM),并发能大幅
提速评测;evals 是离线批处理,并发只加速不改口径(executor.map 保序,结果与串行等价)。
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from pydantic import BaseModel

from agent_lg.evals.dataset import identifier
from agent_lg.evals.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k
from agent_lg.evals.models import Dataset, Query
from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.search import search as _default_search

logger = logging.getLogger(__name__)

SearchFn = Callable[..., list[RetrievedChunk]]


def _dedup_preserve_order(items: list[str]) -> list[str]:
    """按出现顺序去重（同一文档多个 chunk 只留首次出现的排名）。

    chunk 级窗口下：检索单位是 chunk，但命中判定是文档级(match_mode=source)。
    同一文档的多个 chunk 规约成同一标识，去重后该文档只算一次命中、保留其最靠前的排名。
    不去重会让 recall/nDCG 分子重复计数 → >1（真实数据实测 recall@5=1.775）。
    """
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


class PerQueryResult(BaseModel):
    query_id: str
    retrieved: list[str]
    metrics: dict[str, float]


class RetrievalResult(BaseModel):
    dataset: str
    top_k: int
    macro: dict[str, float]
    per_query: list[PerQueryResult]


def _metrics_for(
    retrieved: list[str], relevant: dict[str, int], k_values: list[int]
) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in k_values:
        out[f"recall@{k}"] = recall_at_k(retrieved, relevant, k)
        out[f"precision@{k}"] = precision_at_k(retrieved, relevant, k)
        out[f"ndcg@{k}"] = ndcg_at_k(retrieved, relevant, k)
    out["mrr"] = mrr(retrieved, relevant)
    return out


def _prewarm_qdrant(settings: object | None) -> None:
    """题级并发前主线程预热 qdrant client 缓存(embedded 模式)。

    根因:每次 search() 都 build_retriever→QdrantStore→_get_qdrant_client。串行时
    首次 new client 建好缓存、后续复用;但多线程首次同时进入时缓存未建立,各线程
    各自 QdrantClient(path=...) 抢 embedded 文件锁 → "already accessed" 崩。主线程
    先建好 path→client 缓存,线程们复用同一 client(embedded 并发只读安全)。
    非 qdrant 后端 / 无 settings / 预热失败都静默跳过(并发仍可跑,只是可能各自建 client)。
    """
    try:
        from agent_lg.rag.settings import RagSettings
        from agent_lg.rag.store import _get_qdrant_client

        s = settings if isinstance(settings, RagSettings) else RagSettings()
        if s.store_backend == "qdrant" and not s.qdrant_url:
            _get_qdrant_client(str(s.qdrant_path))
    except Exception:  # noqa: BLE001 — 预热是优化,失败不阻断评测
        logger.debug("qdrant client 预热跳过", exc_info=True)


def run_retrieval(
    dataset: Dataset,
    *,
    top_k: int,
    k_values: list[int],
    search_fn: SearchFn = _default_search,
    settings: object | None = None,
    concurrency: int = 1,
) -> RetrievalResult:
    """对数据集每题跑 search、规约、算指标,宏平均聚合。

    concurrency>1 时用线程池题级并发(executor.map 保序);默认 1 串行(行为不变)。
    """
    def _eval_query(q: Query) -> PerQueryResult:
        chunks = search_fn(q.question, top_k=top_k, settings=settings)
        retrieved = _dedup_preserve_order(
            [identifier(c.source, c.section, dataset.match_mode) for c in chunks]
        )
        relevant = dataset.relevant_for(q.query_id)
        m = _metrics_for(retrieved, relevant, k_values)
        return PerQueryResult(query_id=q.query_id, retrieved=retrieved, metrics=m)

    if concurrency > 1 and dataset.queries:
        _prewarm_qdrant(settings)  # 并发前建好共享 client,避免多线程抢 embedded 文件锁
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            per_query = list(ex.map(_eval_query, dataset.queries))  # map 保序
    else:
        per_query = [_eval_query(q) for q in dataset.queries]

    macro: dict[str, float] = {}
    if per_query:
        names = per_query[0].metrics.keys()
        for name in names:
            macro[name] = sum(p.metrics[name] for p in per_query) / len(per_query)
    return RetrievalResult(
        dataset=dataset.name, top_k=top_k, macro=macro, per_query=per_query
    )
