"""docx 解析:遍历文档 body,标题样式→HEADING、正文→TEXT、表格压平成 TEXT。

关键坑(见 spec):document.paragraphs 与 document.tables 是分开的列表,直接
拼接丢失交错顺序。必须遍历 body 底层 XML(w:p / w:tbl),按真实顺序处理。

范围(YAGNI):文本为主。图片丢弃;表格压平(单元格 ' | ' 连接,行 '\\n');
.doc 老格式不支持(非 zip,python-docx 打开会抛,由 indexer 兜底 skip)。
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from agent_lg.rag.parse.models import Block, BlockKind, ParsedDocument

_HEADING_RE = re.compile(r"^Heading ([1-9])$")  # "Heading 1".."Heading 9"


class DocxParser:
    """docx Parser:标题样式→HEADING,正文→TEXT,表格压平成 TEXT,图片丢弃。"""

    def parse(self, path: Path, *, source: str) -> ParsedDocument:
        doc = Document(str(path))
        blocks: list[Block] = []
        body = doc.element.body
        idx = 0
        for child in body.iterchildren():
            tag = child.tag  # 形如 '{...}p' / '{...}tbl'
            if tag.endswith("}p"):
                para = Paragraph(child, doc)
                block = self._paragraph_block(para, idx)
                if block is not None:
                    blocks.append(block)
                    idx += 1
            elif tag.endswith("}tbl"):
                table = Table(child, doc)
                block = self._table_block(table, idx)
                if block is not None:
                    blocks.append(block)
                    idx += 1
        return ParsedDocument(blocks=blocks, source=source)

    def _paragraph_block(self, para: Paragraph, idx: int) -> Block | None:
        text = para.text.strip()
        if not text:
            return None  # 空段落跳过
        style = para.style.name if para.style is not None else ""
        m = _HEADING_RE.match(style or "")
        if m:
            return Block(text=text, kind=BlockKind.HEADING,
                         level=int(m.group(1)), locator={"para": idx})
        if style == "Title":
            return Block(text=text, kind=BlockKind.HEADING,
                         level=1, locator={"para": idx})
        return Block(text=text, kind=BlockKind.TEXT, locator={"para": idx})

    def _table_block(self, table: Table, idx: int) -> Block | None:
        rows: list[str] = []
        any_cell = False
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                any_cell = True
            rows.append(" | ".join(cells))
        if not any_cell:
            return None  # 全空表跳过
        joined = "\n".join(rows).strip()
        if not joined:
            return None
        return Block(text=joined, kind=BlockKind.TEXT, locator={"para": idx})
