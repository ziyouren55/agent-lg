"""A 层 retrieval 评测编排:对数据集每 query 跑 search,规约命中,算指标聚合。

search_fn 可注入(测试喂 fake);默认用 rag.search。纯逻辑不注入时间/commit。
"""

from __future__ import annotations

from typing import Callable

from pydantic import BaseModel

from agent_lg.evals.dataset import identifier
from agent_lg.evals.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k
from agent_lg.evals.models import Dataset
from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.search import search as _default_search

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


def run_retrieval(
    dataset: Dataset,
    *,
    top_k: int,
    k_values: list[int],
    search_fn: SearchFn = _default_search,
    settings: object | None = None,
) -> RetrievalResult:
    per_query: list[PerQueryResult] = []
    for q in dataset.queries:
        chunks = search_fn(q.question, top_k=top_k, settings=settings)
        retrieved = _dedup_preserve_order(
            [identifier(c.source, c.section, dataset.match_mode) for c in chunks]
        )
        relevant = dataset.relevant_for(q.query_id)
        m = _metrics_for(retrieved, relevant, k_values)
        per_query.append(
            PerQueryResult(query_id=q.query_id, retrieved=retrieved, metrics=m)
        )

    macro: dict[str, float] = {}
    if per_query:
        names = per_query[0].metrics.keys()
        for name in names:
            macro[name] = sum(p.metrics[name] for p in per_query) / len(per_query)
    return RetrievalResult(
        dataset=dataset.name, top_k=top_k, macro=macro, per_query=per_query
    )
