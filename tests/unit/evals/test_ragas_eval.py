from __future__ import annotations

import pytest

from agent_lg.evals.models import Dataset, Qrel, Query
from agent_lg.evals.ragas_eval import build_samples, run_ragas
from agent_lg.rag.models import RetrievedChunk


def _ds() -> Dataset:
    return Dataset(
        name="t", match_mode="source",
        queries=[Query(query_id="q1", question="Q1", reference_answer="REF")],
        qrels=[Qrel(query_id="q1", source="a.md", grade=1)],
    )


def _ds_multi() -> Dataset:
    return Dataset(
        name="t", match_mode="source",
        queries=[
            Query(query_id=f"q{i}", question=f"Q{i}", reference_answer=f"REF{i}")
            for i in range(5)
        ],
        qrels=[Qrel(query_id="q0", source="a.md", grade=1)],
    )


def _fake_search(question, *, top_k=None, where=None, settings=None):
    return [RetrievedChunk(source="a.md", section="", text=f"CTX:{question}", score=0.9)]


async def _fake_answer(question: str, contexts: list[str]) -> str:
    return f"GEN:{question}"


async def test_build_samples_preserves_query_order() -> None:
    """并发不能打乱顺序:samples[i] 必须对应 queries[i](回归护栏)。"""
    samples = await build_samples(
        _ds_multi(), top_k=5, search_fn=_fake_search, answer_fn=_fake_answer
    )
    assert [s["question"] for s in samples] == [f"Q{i}" for i in range(5)]
    assert [s["answer"] for s in samples] == [f"GEN:Q{i}" for i in range(5)]
    assert [s["ground_truth"] for s in samples] == [f"REF{i}" for i in range(5)]


async def test_build_samples_shapes_ragas_input() -> None:
    samples = await build_samples(_ds(), top_k=5, search_fn=_fake_search, answer_fn=_fake_answer)
    assert len(samples) == 1
    s = samples[0]
    assert s["question"] == "Q1"
    assert s["contexts"] == ["CTX:Q1"]
    assert s["answer"] == "GEN:Q1"
    assert s["ground_truth"] == "REF"


async def test_run_ragas_extracts_metrics() -> None:
    captured = {}

    def _fake_evaluate(samples):
        captured["samples"] = samples
        return {
            "faithfulness": 0.9, "answer_relevancy": 0.8,
            "answer_correctness": 0.7, "context_recall": 0.85,
            "context_precision": 0.75,
        }

    res = await run_ragas(
        _ds(), top_k=5, search_fn=_fake_search,
        answer_fn=_fake_answer, evaluate_fn=_fake_evaluate,
    )
    assert captured["samples"][0]["question"] == "Q1"
    assert res.macro["faithfulness"] == 0.9
    assert res.macro["context_recall"] == 0.85
    assert res.dataset == "t"
