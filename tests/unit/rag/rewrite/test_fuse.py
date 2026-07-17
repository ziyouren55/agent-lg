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
