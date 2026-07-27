"""RetrievedChunk 单测——结构化检索结果 round-trip。"""

from __future__ import annotations

from agent_lg.rag.models import RetrievedChunk


class TestRetrievedChunk:
    def test_fields_round_trip(self) -> None:
        c = RetrievedChunk(
            source="docs/a.md", section="h1 > h2", text="body", score=0.42
        )
        assert c.source == "docs/a.md"
        assert c.section == "h1 > h2"
        assert c.text == "body"
        assert c.score == 0.42

    def test_section_can_be_empty(self) -> None:
        c = RetrievedChunk(source="a.md", section="", text="body", score=1.0)
        assert c.section == ""

    def test_model_dump_is_plain_dict(self) -> None:
        c = RetrievedChunk(source="a.md", section="s", text="t", score=0.1)
        dumped = c.model_dump()
        assert dumped == {
            "source": "a.md",
            "section": "s",
            "text": "t",
            "score": 0.1,
            # 融合诊断字段默认 None(纯 dense/无融合路径)
            "fused_score": None,
            "leg_ranks": None,
        }

    def test_diagnostic_fields_default_none(self) -> None:
        """不传诊断字段 → None(纯 dense/无融合路径行为不变)。"""
        c = RetrievedChunk(source="a.md", section="s", text="t", score=0.1)
        assert c.fused_score is None
        assert c.leg_ranks is None

    def test_diagnostic_fields_round_trip(self) -> None:
        c = RetrievedChunk(
            source="a.md", section="s", text="t", score=0.1,
            fused_score=0.0328, leg_ranks={"dense": 2, "bm25": 0},
        )
        assert c.fused_score == 0.0328
        assert c.leg_ranks == {"dense": 2, "bm25": 0}
