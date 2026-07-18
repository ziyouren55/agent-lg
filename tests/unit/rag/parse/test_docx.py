"""DocxParser 单测。用 python-docx 真造 .docx 真解析(不 mock 被测层)。"""
from __future__ import annotations

from pathlib import Path

from docx import Document

from agent_lg.rag.parse.base import Parser
from agent_lg.rag.parse.docx import DocxParser, _HEADING_RE
from agent_lg.rag.parse.models import BlockKind


def _make(tmp_path: Path, build) -> Path:
    doc = Document()
    build(doc)
    p = tmp_path / "t.docx"
    doc.save(str(p))
    return p


class TestDocxParser:
    def test_satisfies_protocol(self) -> None:
        assert isinstance(DocxParser(), Parser)

    def test_headings_map_to_heading_blocks(self, tmp_path: Path) -> None:
        def build(doc):
            doc.add_heading("Chapter 1", level=1)
            doc.add_heading("Section 1.1", level=2)
            doc.add_paragraph("body text here")
        p = _make(tmp_path, build)
        doc = DocxParser().parse(p, source="t.docx")
        kinds = [(b.kind, b.level, b.text) for b in doc.blocks]
        assert (BlockKind.HEADING, 1, "Chapter 1") in kinds
        assert (BlockKind.HEADING, 2, "Section 1.1") in kinds
        assert any(b.kind == BlockKind.TEXT and b.text == "body text here"
                   for b in doc.blocks)

    def test_empty_paragraphs_skipped(self, tmp_path: Path) -> None:
        def build(doc):
            doc.add_paragraph("")
            doc.add_paragraph("   ")
            doc.add_paragraph("real")
        p = _make(tmp_path, build)
        doc = DocxParser().parse(p, source="t.docx")
        assert len(doc.blocks) == 1
        assert doc.blocks[0].text == "real"

    def test_table_flattened_to_text(self, tmp_path: Path) -> None:
        def build(doc):
            t = doc.add_table(rows=2, cols=2)
            t.cell(0, 0).text = "a"
            t.cell(0, 1).text = "b"
            t.cell(1, 0).text = "c"
            t.cell(1, 1).text = "d"
        p = _make(tmp_path, build)
        doc = DocxParser().parse(p, source="t.docx")
        tbl = [b for b in doc.blocks if b.kind == BlockKind.TEXT]
        assert len(tbl) == 1
        assert "a | b" in tbl[0].text
        assert "c | d" in tbl[0].text

    def test_paragraph_table_interleave_order(self, tmp_path: Path) -> None:
        """段落→表格→段落 的原始顺序必须保持(钉死 XML 顺序坑)。"""
        def build(doc):
            doc.add_paragraph("before")
            t = doc.add_table(rows=1, cols=1)
            t.cell(0, 0).text = "IN_TABLE"
            doc.add_paragraph("after")
        p = _make(tmp_path, build)
        doc = DocxParser().parse(p, source="t.docx")
        texts = [b.text for b in doc.blocks]
        assert texts == ["before", "IN_TABLE", "after"]

    def test_empty_docx_yields_no_blocks(self, tmp_path: Path) -> None:
        p = _make(tmp_path, lambda doc: None)
        doc = DocxParser().parse(p, source="empty.docx")
        assert doc.blocks == []

    def test_heading_0_style_not_heading(self) -> None:
        """Heading 0 不在 spec 范围(N=1..9),正则不应匹配。"""
        assert _HEADING_RE.match("Heading 0") is None

    def test_all_empty_cells_table_skipped(self, tmp_path: Path) -> None:
        """全空单元格的表格应跳过,不产出 TEXT block。"""
        def build(doc):
            doc.add_table(rows=2, cols=2)  # 所有单元格留空
        p = _make(tmp_path, build)
        doc = DocxParser().parse(p, source="t.docx")
        assert doc.blocks == []
