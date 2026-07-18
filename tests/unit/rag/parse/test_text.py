"""TextParser 单测。"""
from __future__ import annotations

from pathlib import Path


class TestTextParser:
    def test_splits_on_blank_lines(self, tmp_path: Path) -> None:
        from agent_lg.rag.parse.base import Parser
        from agent_lg.rag.parse.models import BlockKind
        from agent_lg.rag.parse.text import TextParser

        parser = TextParser()
        assert isinstance(parser, Parser)  # 满足 Protocol
        p = tmp_path / "p.txt"
        p.write_text("para one\nline two\n\npara two\n", encoding="utf-8")
        doc = parser.parse(p, source="p.txt")
        assert doc.source == "p.txt"
        assert len(doc.blocks) == 2
        assert all(b.kind == BlockKind.TEXT for b in doc.blocks)
        assert all(b.level is None for b in doc.blocks)
        assert doc.blocks[0].text == "para one\nline two"
        assert doc.blocks[1].text == "para two"

    def test_locator_has_start_line(self, tmp_path: Path) -> None:
        from agent_lg.rag.parse.text import TextParser

        p = tmp_path / "p.txt"
        p.write_text("first\n\nsecond\n", encoding="utf-8")
        doc = TextParser().parse(p, source="p.txt")
        assert doc.blocks[0].locator["line"] == 1
        assert doc.blocks[1].locator["line"] == 3

    def test_empty_text_yields_no_blocks(self, tmp_path: Path) -> None:
        from agent_lg.rag.parse.text import TextParser

        p = tmp_path / "empty.txt"
        p.write_text("\n\n  \n", encoding="utf-8")
        doc = TextParser().parse(p, source="empty.txt")
        assert doc.blocks == []
