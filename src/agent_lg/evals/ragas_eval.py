"""B 层 ragas 评测编排。

组装(build_samples)与指标提取(run_ragas)是被测契约,不 mock;evaluate_fn
(ragas judge,外部 LLM 边界)与 answer_fn(生成 LLM)是注入点,单测喂 fake。
真实跑时 evaluate_fn=真 ragas.evaluate、answer_fn=真 LLM(走 E2E,见 Task 7)。
"""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable

from pydantic import BaseModel

from agent_lg.evals.models import Dataset, Query
from agent_lg.rag.models import RetrievedChunk

SearchFn = Callable[..., list[RetrievedChunk]]
AnswerFn = Callable[[str, list[str]], Awaitable[str]]
EvaluateFn = Callable[[list[dict]], dict[str, float]]

_RAGAS_METRICS = [
    "faithfulness", "answer_relevancy", "answer_correctness",
    "context_recall", "context_precision",
]


class RagasResult(BaseModel):
    dataset: str
    top_k: int
    macro: dict[str, float]
    per_query: list[dict]


async def _build_one(
    q: Query, *, top_k: int, search_fn: SearchFn, answer_fn: AnswerFn
) -> dict:
    """单 query:sync search(本地快) + await answer(LLM)。协程内 sync 调 search 是标准做法。"""
    chunks = search_fn(q.question, top_k=top_k)
    contexts = [c.text for c in chunks]
    answer = await answer_fn(q.question, contexts)
    return {
        "question": q.question,
        "contexts": contexts,
        "answer": answer,
        "ground_truth": q.reference_answer,
    }


async def build_samples(
    dataset: Dataset, *, top_k: int, search_fn: SearchFn, answer_fn: AnswerFn
) -> list[dict]:
    """并发组装所有 query 的 ragas 样本。gather 保序:结果顺序 == 输入顺序。"""
    return list(await asyncio.gather(*[
        _build_one(q, top_k=top_k, search_fn=search_fn, answer_fn=answer_fn)
        for q in dataset.queries
    ]))


async def run_ragas(
    dataset: Dataset,
    *,
    top_k: int,
    search_fn: SearchFn,
    answer_fn: AnswerFn,
    evaluate_fn: EvaluateFn,
) -> RagasResult:
    """组装样本 → evaluate_fn 打分 → 提取五指标。evaluate_fn 同步(ragas 并发靠 RunConfig)。"""
    samples = await build_samples(dataset, top_k=top_k, search_fn=search_fn, answer_fn=answer_fn)
    scores = evaluate_fn(samples)
    macro = {m: float(scores[m]) for m in _RAGAS_METRICS if m in scores}
    return RagasResult(dataset=dataset.name, top_k=top_k, macro=macro, per_query=samples)
