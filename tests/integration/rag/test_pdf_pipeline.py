"""pdf 端到端:真 pdf → build_parser → split → 断言 section/表格进 chunk。

不发网络(不 embed),只验证解析+切分链路。
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.platypus import Table as RLTable, TableStyle

from agent_lg.rag.service import build_parser, build_splitter
from agent_lg.rag.settings import RagSettings


def test_pdf_parse_split_section_and_table(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")

    p = tmp_path / "manual.pdf"
    c = canvas.Canvas(str(p), pagesize=letter)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(72, 740, "Product Manual")
    c.setFont("Helvetica", 10)
    c.drawString(72, 700, "install steps described in this paragraph one")
    c.drawString(72, 685, "install steps described in this paragraph two")
    c.drawString(72, 670, "install steps described in this paragraph three")
    # colWidths 必须指定,否则 Layout 探测不出列宽 → 无 " | " 分隔(Task2 踩坑)
    t = RLTable([["port", "value"], ["http", "8080"]], colWidths=[100, 100])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 1, colors.black),
                           ("FONTSIZE", (0, 0), (-1, -1), 10)]))
    w, h = t.wrapOn(c, 400, 200)
    t.drawOn(c, 72, 620 - h)
    c.save()

    doc = build_parser(p).parse(p, source="manual.pdf")
    chunks = build_splitter(RagSettings()).split(doc)

    # section 路径来自大字号标题
    all_sections = " ".join(ch.section for ch in chunks)
    assert "Product Manual" in all_sections
    # 表格里的字进了某个 chunk 正文
    all_text = " ".join(ch.text for ch in chunks)
    assert "8080" in all_text
    assert "port | value" in all_text
