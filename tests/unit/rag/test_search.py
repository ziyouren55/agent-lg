"""_format_result 单测——喂真 RetrievedChunk,断输出串。

被测契约是 CLI 展示格式化本身(纯函数,无 I/O),不 mock。验证:
- 纯 dense(fused_score=None)→ 老 score 格式,行为不变;
- 融合路径(fused_score 有值)→ 显 rrf 分 + 腿来源(名次 1-based);
- reranked=True → 展示层标注(诊断字段仍反映融合阶段)。
"""

from __future__ import annotations

from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.search import _format_result


def _c(**kw: object) -> RetrievedChunk:
    base: dict[str, object] = dict(source="a.md", section="S", text="body", score=0.5)
    base.update(kw)
    return RetrievedChunk(**base)  # type: ignore[arg-type]


def test_pure_dense_keeps_old_score_format() -> None:
    """fused_score=None(纯 dense/无融合)→ 老 (score=…) 格式,不变。"""
    out = _format_result(1, _c(score=0.3860))
    assert "(score=0.3860)" in out
    assert "rrf=" not in out
    assert out.startswith("[1] a.md · S")


def test_fused_shows_rrf_score() -> None:
    """fused_score 有值 → 显 rrf 分(真实排序键),不显原始 score。"""
    out = _format_result(2, _c(score=69.9545, fused_score=0.0328, leg_ranks={"bm25": 0}))
    assert "(rrf=0.0328)" in out
    assert "score=69.9545" not in out


def test_fused_annotates_leg_ranks_one_based() -> None:
    """leg_ranks 转 1-based 显示,按腿名排序。dense#3, bm25#1(rank 2/0)。"""
    out = _format_result(1, _c(fused_score=0.05, leg_ranks={"dense": 2, "bm25": 0}))
    assert "← bm25 #1, dense #3" in out  # sorted by 腿名:bm25 在前


def test_fused_without_leg_ranks_shows_rrf_only() -> None:
    """有 fused_score 但 leg_ranks 为 None → 只显 rrf,不加来源尾巴。"""
    out = _format_result(1, _c(fused_score=0.05, leg_ranks=None))
    assert "(rrf=0.0500)" in out
    assert "←" not in out


def test_reranked_flag_does_not_change_per_result_format() -> None:
    """reranked 标注是命中数那行的事(main 负责);_format_result 单条格式不受其影响。"""
    a = _format_result(1, _c(fused_score=0.05, leg_ranks={"dense": 0}), reranked=True)
    b = _format_result(1, _c(fused_score=0.05, leg_ranks={"dense": 0}), reranked=False)
    assert a == b
