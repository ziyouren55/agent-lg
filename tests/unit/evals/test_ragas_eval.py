from __future__ import annotations

from agent_lg.evals.models import Dataset, Qrel, Query
from agent_lg.evals.ragas_eval import build_samples, run_ragas
from agent_lg.rag.models import RetrievedChunk


def _ds() -> Dataset:
    return Dataset(
        name="t", match_mode="source",
        queries=[Query(query_id="q1", question="Q1", reference_answer="REF")],
        qrels=[Qrel(query_id="q1", source="a.md", grade=1)],
    )


def _fake_search(question, *, top_k=None, where=None, settings=None):
    return [RetrievedChunk(source="a.md", section="", text="CTX", score=0.9)]


def _fake_answer(question: str, contexts: list[str]) -> str:
    return "GEN"


def test_build_samples_shapes_ragas_input() -> None:
    samples = build_samples(_ds(), top_k=5, search_fn=_fake_search, answer_fn=_fake_answer)
    assert len(samples) == 1
    s = samples[0]
    assert s["question"] == "Q1"
    assert s["contexts"] == ["CTX"]
    assert s["answer"] == "GEN"
    assert s["ground_truth"] == "REF"


def test_run_ragas_extracts_metrics() -> None:
    captured = {}

    def _fake_evaluate(samples):
        captured["samples"] = samples
        # 模拟 ragas.evaluate 返回:{指标名: 分值}
        return {
            "faithfulness": 0.9, "answer_relevancy": 0.8,
            "answer_correctness": 0.7, "context_recall": 0.85,
            "context_precision": 0.75,
        }

    res = run_ragas(
        _ds(), top_k=5, search_fn=_fake_search,
        answer_fn=_fake_answer, evaluate_fn=_fake_evaluate,
    )
    # 组装的样本被传给 evaluate(验组装契约,没被 mock 掉)
    assert captured["samples"][0]["question"] == "Q1"
    # 指标被正确提取进 macro
    assert res.macro["faithfulness"] == 0.9
    assert res.macro["context_recall"] == 0.85
    assert res.dataset == "t"
