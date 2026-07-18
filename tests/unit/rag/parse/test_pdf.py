"""PdfParser 单测。用 reportlab 真造 pdf,pdfplumber 真解析(不 mock 被测层)。"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from agent_lg.rag.parse.base import Parser
from agent_lg.rag.parse.models import BlockKind
from agent_lg.rag.parse.pdf import PdfParser


def _make_pdf(tmp_path: Path, draw) -> Path:
    """draw(canvas) 画内容,存成真 pdf 返回路径。"""
    p = tmp_path / "t.pdf"
    c = canvas.Canvas(str(p), pagesize=letter)
    draw(c)
    c.save()
    return p


def _grid_style():
    from reportlab.lib import colors
    from reportlab.platypus import TableStyle
    return TableStyle([
        ("GRID", (0, 0), (-1, -1), 1, colors.black),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
    ])


class TestPdfParserSkeleton:
    def test_satisfies_protocol(self) -> None:
        assert isinstance(PdfParser(), Parser)

    def test_body_lines_to_text_blocks(self, tmp_path: Path) -> None:
        def draw(c):
            c.setFont("Helvetica", 10)
            c.drawString(72, 720, "first body line")
            c.drawString(72, 700, "second body line")
        p = _make_pdf(tmp_path, draw)
        doc = PdfParser().parse(p, source="t.pdf")
        texts = [b.text for b in doc.blocks]
        assert "first body line" in texts
        assert "second body line" in texts
        assert all(b.kind == BlockKind.TEXT for b in doc.blocks)


class TestPdfHeadingDetection:
    def test_font_size_headings(self, tmp_path: Path) -> None:
        """大字号加粗→HEADING,字号分档映射 level;正文→TEXT。"""
        def draw(c):
            c.setFont("Helvetica-Bold", 20)
            c.drawString(72, 740, "Big Title")
            c.setFont("Helvetica-Bold", 14)
            c.drawString(72, 710, "Section Head")
            c.setFont("Helvetica", 10)
            # 多行正文,让 10pt 成为字号众数(base_size)
            c.drawString(72, 680, "body text line one here now")
            c.drawString(72, 660, "body text line two here now")
            c.drawString(72, 640, "body text line three here")
        p = _make_pdf(tmp_path, draw)
        doc = PdfParser().parse(p, source="t.pdf")
        by_text = {b.text: b for b in doc.blocks}
        assert by_text["Big Title"].kind == BlockKind.HEADING
        assert by_text["Section Head"].kind == BlockKind.HEADING
        # 字号分档:20 → level 1,14 → level 2
        assert by_text["Big Title"].level == 1
        assert by_text["Section Head"].level == 2
        # 正文仍是 TEXT
        assert by_text["body text line one here now"].kind == BlockKind.TEXT

    def test_bold_body_not_heading(self, tmp_path: Path) -> None:
        """字号=基准的加粗行不是标题(size > base_size 是必要条件)。"""
        def draw(c):
            c.setFont("Helvetica", 10)
            c.drawString(72, 740, "normal body line alpha here")
            c.drawString(72, 720, "normal body line beta here")
            c.drawString(72, 700, "normal body line gamma here")
            c.setFont("Helvetica-Bold", 10)  # 同字号,仅加粗
            c.drawString(72, 680, "bold same size line")
        p = _make_pdf(tmp_path, draw)
        doc = PdfParser().parse(p, source="t.pdf")
        by_text = {b.text: b for b in doc.blocks}
        assert by_text["bold same size line"].kind == BlockKind.TEXT


class TestPdfTable:
    def _draw_table(self, c, x, y, grid):
        """在 (x,y) 画一个简单网格表(线 + 单元格文字),让 pdfplumber 能识别。"""
        from reportlab.platypus import Table as RLTable
        t = RLTable(grid)
        t.setStyle(_grid_style())
        w, h = t.wrapOn(c, 400, 200)
        t.drawOn(c, x, y - h)

    def test_table_flattened(self, tmp_path: Path) -> None:
        def draw(c):
            self._draw_table(c, 72, 740, [["port", "value"], ["http", "8080"]])
        p = _make_pdf(tmp_path, draw)
        doc = PdfParser().parse(p, source="t.pdf")
        all_text = "\n".join(b.text for b in doc.blocks)
        assert "port | value" in all_text
        assert "http | 8080" in all_text

    def test_empty_cells_table_skipped(self, tmp_path: Path) -> None:
        def draw(c):
            self._draw_table(c, 72, 740, [["", ""], ["", ""]])
        p = _make_pdf(tmp_path, draw)
        doc = PdfParser().parse(p, source="t.pdf")
        # 全空表不产出任何 block(该 pdf 只有一个空表、无正文 → 0 block)
        assert doc.blocks == []

    def test_body_table_dedup(self, tmp_path: Path) -> None:
        """表格里的字不在正文 block 里重复出现。"""
        def draw(c):
            c.setFont("Helvetica", 10)
            c.drawString(72, 760, "intro paragraph before table")
            self._draw_table(c, 72, 730, [["uniquecellword", "x"]])
        p = _make_pdf(tmp_path, draw)
        doc = PdfParser().parse(p, source="t.pdf")
        # uniquecellword 只应出现在一个(表格)block 里
        hits = [b for b in doc.blocks if "uniquecellword" in b.text]
        assert len(hits) == 1
        assert "|" in hits[0].text  # 是表格块
