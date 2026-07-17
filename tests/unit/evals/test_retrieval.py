from __future__ import annotations

import math

from agent_lg.evals.models import Dataset, Qrel, Query
from agent_lg.evals.retrieval import run_retrieval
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
