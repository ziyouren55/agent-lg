from __future__ import annotations

from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.rerank.reorder import apply_order


def _chunks(n: int) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(source=f"{i}.md", section="", text=f"c{i}", score=1.0 - i * 0.1)
        for i in range(n)
    ]


def test_full_reorder() -> None:
    cs = _chunks(3)
    out = apply_order(cs, [2, 0, 1])
    assert [c.text for c in out] == ["c2", "c0", "c1"]


def test_missing_indices_appended_in_original_order() -> None:
    """order 只排了部分 → 漏的按原序补尾,不丢结果。"""
    cs = _chunks(3)
    out = apply_order(cs, [2])
    assert [c.text for c in out] == ["c2", "c0", "c1"]


def test_out_of_range_and_duplicate_ignored() -> None:
    cs = _chunks(3)
    out = apply_order(cs, [1, 1, 99, 0])  # 重复 1、越界 99 忽略
    assert [c.text for c in out] == ["c1", "c0", "c2"]


def test_empty_order_returns_original() -> None:
    cs = _chunks(3)
    assert apply_order(cs, []) == cs


def test_result_is_permutation() -> None:
    cs = _chunks(4)
    out = apply_order(cs, [3, 3, 0])
    assert len(out) == 4
    assert {c.text for c in out} == {"c0", "c1", "c2", "c3"}
