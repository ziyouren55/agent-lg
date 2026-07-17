"""B 层 ragas 评测编排。

组装(build_samples)与指标提取(run_ragas)是被测契约,不 mock;evaluate_fn
(ragas judge,外部 LLM 边界)与 answer_fn(生成 LLM)是注入点,单测喂 fake。
真实跑时 evaluate_fn=真 ragas.evaluate、answer_fn=真 LLM(走 E2E,见 Task 7)。
"""

from __future__ import annotations

from typing import Callable

from pydantic import BaseModel

from agent_lg.evals.models import Dataset
from agent_lg.rag.models import RetrievedChunk

SearchFn = Callable[..., list[RetrievedChunk]]
AnswerFn = Callable[[str, list[str]], str]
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


def build_samples(
    dataset: Dataset, *, top_k: int, search_fn: SearchFn, answer_fn: AnswerFn
) -> list[dict]:
    """每 query:search 取 contexts、生成答案,组 ragas 样本。纯组装,可测。"""
    samples: list[dict] = []
    for q in dataset.queries:
        chunks = search_fn(q.question, top_k=top_k)
        contexts = [c.text for c in chunks]
        answer = answer_fn(q.question, contexts)
        samples.append({
            "question": q.question,
            "contexts": contexts,
            "answer": answer,
            "ground_truth": q.reference_answer,
        })
    return samples


def run_ragas(
    dataset: Dataset,
    *,
    top_k: int,
    search_fn: SearchFn,
    answer_fn: AnswerFn,
    evaluate_fn: EvaluateFn,
) -> RagasResult:
    """组装样本 → evaluate_fn 打分 → 提取五指标。evaluate_fn 注入(测试 mock judge)。"""
    samples = build_samples(dataset, top_k=top_k, search_fn=search_fn, answer_fn=answer_fn)
    scores = evaluate_fn(samples)
    macro = {m: float(scores[m]) for m in _RAGAS_METRICS if m in scores}
    return RagasResult(dataset=dataset.name, top_k=top_k, macro=macro, per_query=samples)
