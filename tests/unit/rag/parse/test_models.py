"""Block / BlockKind / ParsedDocument 结构单测。"""
from __future__ import annotations


class TestBlockModels:
    def test_block_defaults(self) -> None:
        from agent_lg.rag.parse.models import Block, BlockKind

        b = Block(text="hi", kind=BlockKind.TEXT)
        assert b.level is None
        assert b.locator == {}

    def test_heading_block_with_level_and_locator(self) -> None:
        from agent_lg.rag.parse.models import Block, BlockKind

        b = Block(text="标题", kind=BlockKind.HEADING, level=2, locator={"line": 5})
        assert b.kind == BlockKind.HEADING
        assert b.level == 2
        assert b.locator["line"] == 5

    def test_block_kind_values(self) -> None:
        from agent_lg.rag.parse.models import BlockKind

        assert BlockKind.HEADING.value == "heading"
        assert BlockKind.TEXT.value == "text"
        assert BlockKind.CODE.value == "code"

    def test_parsed_document(self) -> None:
        from agent_lg.rag.parse.models import Block, BlockKind, ParsedDocument

        doc = ParsedDocument(
            blocks=[Block(text="x", kind=BlockKind.TEXT)], source="a.md"
        )
        assert len(doc.blocks) == 1
        assert doc.source == "a.md"
