"""docx 端到端:真 docx → build_parser → split → 断言 section/表格进 chunk。

不发网络(不 embed),只验证解析+切分链路。
"""
from __future__ import annotations

from pathlib import Path

from docx import Document

from agent_lg.rag.service import build_parser, build_splitter
from agent_lg.rag.settings import RagSettings


def test_docx_parse_split_section_and_table(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")

    d = Document()
    d.add_heading("产品手册", level=1)
    d.add_heading("安装步骤", level=2)
    d.add_paragraph("先下载安装包,然后运行。")
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).text = "端口"
    t.cell(0, 1).text = "8080"
    p = tmp_path / "manual.docx"
    d.save(str(p))

    doc = build_parser(p).parse(p, source="manual.docx")
    chunks = build_splitter(RagSettings()).split(doc)

    # section 路径来自标题
    all_sections = " ".join(c.section for c in chunks)
    assert "产品手册" in all_sections
    assert "安装步骤" in all_sections
    # 表格里的字进了某个 chunk 正文
    all_text = " ".join(c.text for c in chunks)
    assert "端口" in all_text
    assert "8080" in all_text
