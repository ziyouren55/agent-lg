"""PdfParser 单测。reportlab 真造 pdf,PyMuPDF4LLM Layout 真解析(不 mock 被测层)。"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from agent_lg.rag.parse.base import Parser
from agent_lg.rag.parse.models import BlockKind
from agent_lg.rag.parse.pdf import PdfParser


def _make_pdf(tmp_path: Path, draw) -> Path:
    """draw(canvas) 画内容,存成真 pdf 返回路径。多页用 c.showPage()。"""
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

    def test_body_and_heading(self, tmp_path: Path) -> None:
        """24pt 大标题→HEADING;11pt 正文→TEXT。(实测 Layout 稳定分类)"""
        def draw(c):
            c.setFont("Helvetica-Bold", 24)
            c.drawString(72, 740, "Chapter One Introduction")
            c.setFont("Helvetica", 11)
            for i, y in enumerate(range(700, 560, -18)):
                c.drawString(72, y, f"This is body paragraph line {i} with enough prose words here now.")
        p = _make_pdf(tmp_path, draw)
        doc = PdfParser().parse(p, source="t.pdf")
        by_text = {b.text: b for b in doc.blocks}
        assert "Chapter One Introduction" in by_text
        assert by_text["Chapter One Introduction"].kind == BlockKind.HEADING
        assert by_text["Chapter One Introduction"].level == 1
        # 正文块存在且为 TEXT
        assert any(b.kind == BlockKind.TEXT and "body paragraph" in b.text for b in doc.blocks)


class TestPdfHeadingLevels:
    def test_multi_level_headings(self, tmp_path: Path) -> None:
        """22pt→level 1,16pt→level 2(实测 Layout header_level)。"""
        def draw(c):
            c.setFont("Helvetica-Bold", 22)
            c.drawString(72, 740, "Section A Heading")
            c.setFont("Helvetica-Bold", 16)
            c.drawString(72, 700, "Subsection A One Details")
            c.setFont("Helvetica", 11)
            for i, y in enumerate(range(660, 520, -18)):
                c.drawString(72, y, f"Body under subsection line {i} with filler words here today now.")
        p = _make_pdf(tmp_path, draw)
        doc = PdfParser().parse(p, source="t.pdf")
        by_text = {b.text: b for b in doc.blocks}
        assert by_text["Section A Heading"].kind == BlockKind.HEADING
        assert by_text["Section A Heading"].level == 1
        assert by_text["Subsection A One Details"].kind == BlockKind.HEADING
        assert by_text["Subsection A One Details"].level == 2


class TestPdfTable:
    def _draw_table(self, c, x, y, grid):
        from reportlab.platypus import Table as RLTable
        # Explicit colWidths so PyMuPDF4LLM Layout can detect separate columns
        ncols = len(grid[0]) if grid else 1
        t = RLTable(grid, colWidths=[100] * ncols)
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


class TestClassifyBoxEmptyTable:
    """纯函数级单测覆盖 _classify_box 空表→drop 三条路径。"""

    def test_table_is_none(self) -> None:
        """box.table=None → _flatten_table 返 '' → kind='drop'。"""
        from types import SimpleNamespace
        from agent_lg.rag.parse.pdf import _classify_box

        box = SimpleNamespace(boxclass="table", y0=100.5, table=None)
        result = _classify_box(box, page_index=0)
        assert result.kind == "drop"
        assert result.text == ""
        assert result.level == 0
        assert result.page == 0
        assert result.top == 100.5

    def test_table_extract_all_empty_cells(self) -> None:
        """box.table={'extract':[['',''],['','']]} 全空单元格→kind='drop'。"""
        from types import SimpleNamespace
        from agent_lg.rag.parse.pdf import _classify_box

        box = SimpleNamespace(
            boxclass="table",
            y0=200.0,
            table={"extract": [["", ""], ["", ""]]}
        )
        result = _classify_box(box, page_index=1)
        assert result.kind == "drop"
        assert result.text == ""
        assert result.page == 1

    def test_table_extract_empty_list(self) -> None:
        """box.table={'extract':[]} 空行列表→kind='drop'。"""
        from types import SimpleNamespace
        from agent_lg.rag.parse.pdf import _classify_box

        box = SimpleNamespace(
            boxclass="table",
            y0=300.0,
            table={"extract": []}
        )
        result = _classify_box(box, page_index=2)
        assert result.kind == "drop"
        assert result.text == ""

    def test_table_missing_extract_key(self) -> None:
        """box.table={} 无 extract key→rows=None→kind='drop'。"""
        from types import SimpleNamespace
        from agent_lg.rag.parse.pdf import _classify_box

        box = SimpleNamespace(
            boxclass="table",
            y0=400.0,
            table={}
        )
        result = _classify_box(box, page_index=3)
        assert result.kind == "drop"
        assert result.text == ""

    def test_table_non_empty_cells(self) -> None:
        """对照: box.table={'extract':[['a','b']]} 非空→kind='table'且 text 含'|'。"""
        from types import SimpleNamespace
        from agent_lg.rag.parse.pdf import _classify_box

        box = SimpleNamespace(
            boxclass="table",
            y0=500.0,
            table={"extract": [["a", "b"]]}
        )
        result = _classify_box(box, page_index=4)
        assert result.kind == "table"
        assert "a | b" in result.text
        assert result.level == 0
        assert result.page == 4


class TestRepeatedHeaderDrop:
    def test_cross_page_repeated_header_dropped(self, tmp_path: Path) -> None:
        """同一段大标题文本在 3 页重复出现 → 判为页眉,不产 Block。"""
        def draw(c):
            for _ in range(3):
                c.setFont("Helvetica-Bold", 20)
                c.drawString(72, 750, "Repeated Page Header Text")  # 每页顶部同文本
                c.setFont("Helvetica", 11)
                for i, y in enumerate(range(710, 600, -18)):
                    c.drawString(72, y, f"Unique body content page words line {i} here now today.")
                c.showPage()  # 分页
        p = _make_pdf(tmp_path, draw)
        doc = PdfParser().parse(p, source="t.pdf")
        # 重复页眉文本不应出现在任何 Block
        assert all("Repeated Page Header Text" not in b.text for b in doc.blocks)
        # 正文仍在
        assert any("Unique body content" in b.text for b in doc.blocks)
