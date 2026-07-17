# tests/unit/evals/test_metrics.py
from __future__ import annotations

import math

from agent_lg.evals.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k


class TestRecallAtK:
    def test_all_relevant_found_in_top_k(self) -> None:
        retrieved = ["a", "b", "c"]
        relevant = {"a": 1, "b": 1}
        assert recall_at_k(retrieved, relevant, k=3) == 1.0

    def test_partial_recall(self) -> None:
        retrieved = ["a", "x", "y"]
        relevant = {"a": 1, "b": 1}  # 只找回 a,共 2 个相关
        assert recall_at_k(retrieved, relevant, k=3) == 0.5

    def test_k_cuts_off(self) -> None:
        retrieved = ["x", "y", "a"]  # a 在第 3 位
        relevant = {"a": 1}
        assert recall_at_k(retrieved, relevant, k=2) == 0.0  # 前 2 个没有 a
        assert recall_at_k(retrieved, relevant, k=3) == 1.0

    def test_no_relevant_returns_zero(self) -> None:
        # 无相关标注时 recall 定义为 0(避免 0/0)
        assert recall_at_k(["a"], {}, k=1) == 0.0


class TestPrecisionAtK:
    def test_precision(self) -> None:
        retrieved = ["a", "b", "x"]
        relevant = {"a": 1, "b": 1}
        assert precision_at_k(retrieved, relevant, k=3) == 2 / 3

    def test_precision_k_larger_than_retrieved(self) -> None:
        # k 大于实际返回数时,分母用 k(检索没返满也算没命中的空位)
        retrieved = ["a"]
        relevant = {"a": 1}
        assert precision_at_k(retrieved, relevant, k=5) == 1 / 5

    def test_precision_zero_k(self) -> None:
        assert precision_at_k(["a"], {"a": 1}, k=0) == 0.0


class TestMRR:
    def test_first_hit_rank_one(self) -> None:
        assert mrr(["a", "b"], {"a": 1}) == 1.0

    def test_first_hit_rank_three(self) -> None:
        assert mrr(["x", "y", "a"], {"a": 1}) == 1 / 3

    def test_no_hit(self) -> None:
        assert mrr(["x", "y"], {"a": 1}) == 0.0


class TestNDCGAtK:
    def test_perfect_ranking(self) -> None:
        # 相关项排最前,nDCG=1
        retrieved = ["a", "b", "x"]
        relevant = {"a": 1, "b": 1}
        assert math.isclose(ndcg_at_k(retrieved, relevant, k=3), 1.0)

    def test_graded_relevance(self) -> None:
        # grade 做增益:a(grade2) 排第 1,b(grade1) 排第 2
        retrieved = ["a", "b"]
        relevant = {"a": 2, "b": 1}
        # DCG = 2/log2(2) + 1/log2(3) = 2 + 0.6309 = 2.6309
        # IDCG 同序(已是理想序)= 2.6309 → nDCG=1
        assert math.isclose(ndcg_at_k(retrieved, relevant, k=2), 1.0, rel_tol=1e-6)

    def test_suboptimal_ranking_below_one(self) -> None:
        # 高 grade 排后面 → nDCG<1
        retrieved = ["b", "a"]  # b(1) 在前, a(2) 在后
        relevant = {"a": 2, "b": 1}
        val = ndcg_at_k(retrieved, relevant, k=2)
        assert 0.0 < val < 1.0

    def test_no_relevant_returns_zero(self) -> None:
        assert ndcg_at_k(["a"], {}, k=1) == 0.0
