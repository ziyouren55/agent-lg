"""A 层 retrieval 评测指标——纯函数,无状态,不碰 store/LLM。

约定:retrieved 是按 score 降序的命中标识列表;relevant 是 {标识: grade(≥1)}。
命中 = 标识 ∈ relevant(grade≥1)。所有指标输入输出确定,单测手算对照。
"""

from __future__ import annotations

import math


def _num_relevant(relevant: dict[str, int]) -> int:
    return sum(1 for g in relevant.values() if g >= 1)


def recall_at_k(retrieved: list[str], relevant: dict[str, int], k: int) -> float:
    """前 k 个里命中的相关数 / 相关总数。无相关标注 → 0(避免 0/0)。"""
    total = _num_relevant(relevant)
    if total == 0:
        return 0.0
    hits = sum(1 for x in retrieved[:k] if relevant.get(x, 0) >= 1)
    return hits / total


def precision_at_k(retrieved: list[str], relevant: dict[str, int], k: int) -> float:
    """前 k 个里命中的相关数 / k。分母恒为 k(没返满算空位)。k≤0 → 0。"""
    if k <= 0:
        return 0.0
    hits = sum(1 for x in retrieved[:k] if relevant.get(x, 0) >= 1)
    return hits / k


def mrr(retrieved: list[str], relevant: dict[str, int]) -> float:
    """第一个命中相关项的排名倒数(1/rank)。无命中 → 0。"""
    for i, x in enumerate(retrieved, start=1):
        if relevant.get(x, 0) >= 1:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: dict[str, int], k: int) -> float:
    """用 grade 做增益的归一化 DCG。无相关标注 → 0。

    DCG = Σ grade_i / log2(i+1)(i 从 1 起);IDCG 用相关项 grade 降序排的理想 DCG。
    """
    if _num_relevant(relevant) == 0:
        return 0.0

    def dcg(grades: list[int]) -> float:
        return sum(g / math.log2(i + 1) for i, g in enumerate(grades, start=1))

    got = [relevant.get(x, 0) for x in retrieved[:k]]
    ideal = sorted((g for g in relevant.values() if g >= 1), reverse=True)[:k]
    idcg = dcg(ideal)
    if idcg == 0:
        return 0.0
    return dcg(got) / idcg
