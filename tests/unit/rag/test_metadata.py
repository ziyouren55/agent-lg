"""前缀派生纯函数单测。"""
from __future__ import annotations


class TestPathPrefixes:
    def test_nested_path(self) -> None:
        from agent_lg.rag.metadata import path_prefixes

        assert path_prefixes("a/b/c.md") == ["a", "a/b", "a/b/c.md"]

    def test_single_level(self) -> None:
        from agent_lg.rag.metadata import path_prefixes

        assert path_prefixes("specs/x.md") == ["specs", "specs/x.md"]

    def test_top_level_file(self) -> None:
        from agent_lg.rag.metadata import path_prefixes

        assert path_prefixes("readme.md") == ["readme.md"]

    def test_empty(self) -> None:
        from agent_lg.rag.metadata import path_prefixes

        assert path_prefixes("") == []


class TestSectionPrefixes:
    def test_nested_section(self) -> None:
        from agent_lg.rag.metadata import section_prefixes

        assert section_prefixes("设计 > 背景 > 为什么") == [
            "设计",
            "设计 > 背景",
            "设计 > 背景 > 为什么",
        ]

    def test_single_section(self) -> None:
        from agent_lg.rag.metadata import section_prefixes

        assert section_prefixes("设计") == ["设计"]

    def test_empty_section(self) -> None:
        from agent_lg.rag.metadata import section_prefixes

        assert section_prefixes("") == []
