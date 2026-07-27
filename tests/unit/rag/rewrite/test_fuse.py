from __future__ import annotations

from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.rewrite.fuse import rrf_fuse


def _c(source: str, section: str = "S", text: str = "", score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(source=source, section=section, text=text or source, score=score)


def test_single_list_preserves_order() -> None:
    """单组输入 → 等价原序(N=1 退化,规范化改写走这条)。"""
    lst = [_c("a"), _c("b"), _c("c")]
    out = rrf_fuse([lst])
    assert [x.source for x in out] == ["a", "b", "c"]


def test_dedup_same_chunk_across_lists() -> None:
    """同一 chunk(source+section)跨组 → 累加分,只留一条。"""
    l1 = [_c("a"), _c("b")]
    l2 = [_c("a"), _c("c")]  # a 在两组都排第 1
    out = rrf_fuse([l1, l2])
    sources = [x.source for x in out]
    assert sources.count("a") == 1  # 去重
    assert sources[0] == "a"        # a 两组都靠前 → 累加分最高 → 第 1


def test_rank_fusion_beats_single_high_rank() -> None:
    """跨组一致靠前 > 单组第一。b 在两组都第 2,d 只在一组第 1。"""
    l1 = [_c("d"), _c("b")]
    l2 = [_c("e"), _c("b")]
    out = rrf_fuse([l1, l2])
    # b: 1/(60+1) + 1/(60+1) = 2/61;d: 1/60;b 累加分 > d
    assert out[0].source == "b"


def test_section_distinguishes_dedup() -> None:
    """source 同但 section 不同 → 视为不同 chunk,不去重。"""
    l1 = [_c("a", section="S1")]
    l2 = [_c("a", section="S2")]
    out = rrf_fuse([l1, l2])
    assert len(out) == 2


def test_same_source_section_different_text_not_deduped() -> None:
    """source+section 同但 text 不同(长 section 切成多块)→ 不同 chunk,不去重。

    终审 C1:去重键必须含 text,否则同章节多 chunk 被折叠丢结果。
    """
    lst = [_c("a", section="S", text="块1"), _c("a", section="S", text="块2")]
    out = rrf_fuse([lst])
    assert len(out) == 2  # text 不同 → 不折叠
    assert {c.text for c in out} == {"块1", "块2"}


def test_empty_lists() -> None:
    assert rrf_fuse([]) == []
    assert rrf_fuse([[]]) == []


def test_fused_score_equals_hand_computed_rrf() -> None:
    """输出 chunk.fused_score == 手算 RRF 累加分(真实排序键)。"""
    l1 = [_c("a"), _c("b")]  # a rank0, b rank1
    l2 = [_c("a"), _c("c")]  # a rank0, c rank1
    out = rrf_fuse([l1, l2])
    by_src = {c.source: c for c in out}
    # a 两组都 rank0 → 1/60 + 1/60
    assert by_src["a"].fused_score == 1.0 / 60 + 1.0 / 60
    # b 只在 l1 rank1 → 1/61
    assert by_src["b"].fused_score == 1.0 / 61
    # c 只在 l2 rank1 → 1/61
    assert by_src["c"].fused_score == 1.0 / 61


def test_leg_ranks_keyed_by_leg_name() -> None:
    """leg_ranks 键为腿名、值为该 chunk 在该腿的名次(0-based)。"""
    dense = [_c("a"), _c("b")]  # a dense#0, b dense#1
    bm25 = [_c("b"), _c("a")]  # b bm25#0, a bm25#1
    out = rrf_fuse([dense, bm25], leg_names=["dense", "bm25"])
    by_src = {c.source: c for c in out}
    assert by_src["a"].leg_ranks == {"dense": 0, "bm25": 1}
    assert by_src["b"].leg_ranks == {"dense": 1, "bm25": 0}


def test_leg_ranks_missing_leg_absent_from_dict() -> None:
    """只命中部分腿 → leg_ranks 只含命中的腿(缺腿不出现)。"""
    dense = [_c("a")]  # 只 dense 命中 a
    bm25 = [_c("b")]   # 只 bm25 命中 b
    out = rrf_fuse([dense, bm25], leg_names=["dense", "bm25"])
    by_src = {c.source: c for c in out}
    assert by_src["a"].leg_ranks == {"dense": 0}
    assert by_src["b"].leg_ranks == {"bm25": 0}


def test_same_modality_legs_take_min_rank() -> None:
    """同名腿(multi-query 多条 dense)→ 取该 chunk 最小 rank 合并成一个 dense。"""
    dense0 = [_c("x"), _c("a")]  # a dense0#1
    dense1 = [_c("a"), _c("y")]  # a dense1#0
    out = rrf_fuse([dense0, dense1], leg_names=["dense", "dense"])
    by_src = {c.source: c for c in out}
    assert by_src["a"].leg_ranks == {"dense": 0}  # min(1, 0)


def test_leg_names_default_fallback() -> None:
    """不传 leg_names → 用 leg0/leg1 兜底,不崩。"""
    l1 = [_c("a")]
    l2 = [_c("b")]
    out = rrf_fuse([l1, l2])
    by_src = {c.source: c for c in out}
    assert by_src["a"].leg_ranks == {"leg0": 0}
    assert by_src["b"].leg_ranks == {"leg1": 0}
