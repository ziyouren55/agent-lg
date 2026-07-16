"""TextParser 单测。"""
from __future__ import annotations


class TestTextParser:
    def test_splits_on_blank_lines(self) -> None:
        from agent_lg.rag.parse.base import Parser
        from agent_lg.rag.parse.models import BlockKind
        from agent_lg.rag.parse.text import TextParser

        parser = TextParser()
        assert isinstance(parser, Parser)  # 满足 Protocol
        doc = parser.parse("para one\nline two\n\npara two\n", source="p.txt")
        assert doc.source == "p.txt"
        assert len(doc.blocks) == 2
        assert all(b.kind == BlockKind.TEXT for b in doc.blocks)
        assert all(b.level is None for b in doc.blocks)
        assert doc.blocks[0].text == "para one\nline two"
        assert doc.blocks[1].text == "para two"

    def test_locator_has_start_line(self) -> None:
        from agent_lg.rag.parse.text import TextParser

        doc = TextParser().parse("first\n\nsecond\n", source="p.txt")
        # 第一段从第 1 行起，第二段从第 3 行起（1-indexed）
        assert doc.blocks[0].locator["line"] == 1
        assert doc.blocks[1].locator["line"] == 3

    def test_empty_text_yields_no_blocks(self) -> None:
        from agent_lg.rag.parse.text import TextParser

        doc = TextParser().parse("\n\n  \n", source="empty.txt")
        assert doc.blocks == []
