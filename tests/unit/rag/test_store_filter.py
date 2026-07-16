"""MetadataFilter 模型单测。"""
from __future__ import annotations


class TestMetadataFilter:
    def test_empty_by_default(self) -> None:
        from agent_lg.rag.store import MetadataFilter

        f = MetadataFilter()
        assert f.source_prefix is None
        assert f.section_prefix is None
        assert f.is_empty() is True

    def test_not_empty_with_source(self) -> None:
        from agent_lg.rag.store import MetadataFilter

        f = MetadataFilter(source_prefix="specs")
        assert f.is_empty() is False

    def test_not_empty_with_section(self) -> None:
        from agent_lg.rag.store import MetadataFilter

        f = MetadataFilter(section_prefix="设计")
        assert f.is_empty() is False
