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
