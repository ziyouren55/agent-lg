from __future__ import annotations

import math

from agent_lg.evals.models import Dataset, Qrel, Query
from agent_lg.evals.retrieval import _dedup_preserve_order, run_retrieval
from agent_lg.rag.models import RetrievedChunk


def _make_search(mapping):
    """构造 fake search:query_id 无关,按 question 文本返回预设 chunk 列表。"""
    def _search(question, *, top_k=None, where=None, settings=None):
        return mapping[question]
    return _search


def test_run_retrieval_computes_macro_and_per_query() -> None:
    ds = Dataset(
        name="t", match_mode="source",
        queries=[
            Query(query_id="q1", question="Q1"),
            Query(query_id="q2", question="Q2"),
        ],
        qrels=[
            Qrel(query_id="q1", source="a.md", grade=1),
            Qrel(query_id="q2", source="b.md", grade=1),
        ],
    )
    fake = _make_search({
        # q1: a.md 排第 1 → recall@1=1, mrr=1
        "Q1": [RetrievedChunk(source="a.md", section="", text="", score=0.9),
               RetrievedChunk(source="x.md", section="", text="", score=0.5)],
        # q2: b.md 排第 2 → recall@1=0, recall@3=1, mrr=0.5
        "Q2": [RetrievedChunk(source="y.md", section="", text="", score=0.9),
               RetrievedChunk(source="b.md", section="", text="", score=0.5)],
    })
    res = run_retrieval(ds, top_k=3, k_values=[1, 3], search_fn=fake)

    assert res.dataset == "t"
    assert res.top_k == 3
    assert len(res.per_query) == 2
    # 宏平均 recall@1 = (1 + 0)/2 = 0.5
    assert math.isclose(res.macro["recall@1"], 0.5)
    # 宏平均 recall@3 = (1 + 1)/2 = 1.0
    assert math.isclose(res.macro["recall@3"], 1.0)
    # 宏平均 mrr = (1 + 0.5)/2 = 0.75
    assert math.isclose(res.macro["mrr"], 0.75)


def test_source_section_mode_uses_section() -> None:
    ds = Dataset(
        name="t", match_mode="source_section",
        queries=[Query(query_id="q1", question="Q1")],
        qrels=[Qrel(query_id="q1", source="a.md", section="Intro", grade=1)],
    )
    fake = _make_search({
        # source 同但 section 不同 → source_section 模式下不算命中
        "Q1": [RetrievedChunk(source="a.md", section="Other", text="", score=0.9)],
    })
    res = run_retrieval(ds, top_k=3, k_values=[1], search_fn=fake)
    assert res.macro["recall@1"] == 0.0


def test_same_source_multiple_chunks_dedup() -> None:
    """同一文档多个 chunk 命中 → 去重后只算一次，recall 不超 1（真实数据暴露的 bug）。

    chunk 级窗口下 retrieved 是按 source 去重的文档序列，precision@k 分母恒为 k
    (即使去重后文档数 < k)——精度值偏低是该口径的正常表现，不是 bug。
    """
    ds = Dataset(
        name="t", match_mode="source",
        queries=[Query(query_id="q1", question="Q1")],
        qrels=[Qrel(query_id="q1", source="a.md", grade=1)],
    )
    # 检索回同一文档 a.md 的 3 个 chunk（section 不同但 source 同）
    fake = _make_search({
        "Q1": [
            RetrievedChunk(source="a.md", section="S1", text="", score=0.9),
            RetrievedChunk(source="a.md", section="S2", text="", score=0.8),
            RetrievedChunk(source="a.md", section="S3", text="", score=0.7),
        ],
    })
    res = run_retrieval(ds, top_k=5, k_values=[3, 5], search_fn=fake)
    # a.md 是唯一相关文档，找到了 → recall=1.0，绝不 >1
    assert res.macro["recall@3"] == 1.0
    assert res.macro["recall@5"] == 1.0
    assert res.macro["ndcg@5"] <= 1.0  # nDCG 也不超 1
    # per_query.retrieved 去重后只有 1 个 a.md
    assert res.per_query[0].retrieved == ["a.md"]


def test_dedup_preserve_order() -> None:
    """_dedup_preserve_order 保序去重纯函数。"""
    assert _dedup_preserve_order(["a", "a", "b", "a", "c"]) == ["a", "b", "c"]
    assert _dedup_preserve_order([]) == []
    assert _dedup_preserve_order(["x"]) == ["x"]


def test_concurrency_preserves_per_query_order_and_results() -> None:
    """concurrency>1 题级并发:per_query 顺序与 dataset.queries 一致,结果与串行相同。

    并发只加速,不改口径。fake search 按 question 返回固定结果,并发/串行必须等价。
    """
    queries = [Query(query_id=f"q{i}", question=f"Q{i}") for i in range(10)]
    qrels = [Qrel(query_id=f"q{i}", source=f"{i}.md", grade=1) for i in range(10)]
    ds = Dataset(name="t", match_mode="source", queries=queries, qrels=qrels)
    # 每题命中自己的 {i}.md(排第 1) → recall@1=1
    fake = _make_search({
        f"Q{i}": [RetrievedChunk(source=f"{i}.md", section="", text="", score=0.9)]
        for i in range(10)
    })
    serial = run_retrieval(ds, top_k=3, k_values=[1], search_fn=fake)
    concurrent = run_retrieval(ds, top_k=3, k_values=[1], search_fn=fake, concurrency=4)

    # per_query 顺序严格一致(executor.map 保序,不是 as_completed 乱序)
    assert [p.query_id for p in concurrent.per_query] == [f"q{i}" for i in range(10)]
    assert [p.query_id for p in concurrent.per_query] == [p.query_id for p in serial.per_query]
    # 宏平均与串行完全相同
    assert concurrent.macro == serial.macro


def test_concurrency_default_serial() -> None:
    """concurrency 默认 1 → 串行行为不变(回归护栏)。"""
    ds = Dataset(
        name="t", match_mode="source",
        queries=[Query(query_id="q1", question="Q1")],
        qrels=[Qrel(query_id="q1", source="a.md", grade=1)],
    )
    fake = _make_search({"Q1": [RetrievedChunk(source="a.md", section="", text="", score=0.9)]})
    res = run_retrieval(ds, top_k=3, k_values=[1], search_fn=fake)
    assert res.macro["recall@1"] == 1.0
