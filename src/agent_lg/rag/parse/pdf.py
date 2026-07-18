"""pdf 解析:pdfplumber 逐页抽正文行,字号分档+加粗+行独占恢复标题,表格压平。

范围(见 spec §1,YAGNI):只做有文本层 pdf。OCR 不做;扫描件/图片型页(0 字符)
逐页跳过;图片丢弃;质量自检(乱序检测)独立下一轮。

关键坑(spec §3.4):表格文字同时出现在 extract_text_lines 和 find_tables,
需按表格 bbox 纵向区间从正文流排除,避免重复入库。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

from agent_lg.rag.parse.models import Block, BlockKind, ParsedDocument

_logger = logging.getLogger(__name__)


@dataclass
class _Line:
    """一行的派生信号(spec §3.2)。table 块用 text+top,size/bold/width 取占位。"""

    text: str
    top: float
    size: float  # 该行字号众数;表格块置 0.0(不参与标题判定)
    bold: bool
    width: float
    is_table: bool = False


class PdfParser:
    """pdf Parser:字号分档+加粗+行独占→HEADING,正文→TEXT,表格压平→TEXT,图片丢弃。"""

    def parse(self, path: Path, *, source: str) -> ParsedDocument:
        lines: list[_Line] = []
        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages:
                try:
                    lines.extend(self._page_lines(page))
                except Exception as exc:  # noqa: BLE001
                    _logger.warning("skip pdf page in %s: %s", source, exc)
                    continue
        blocks = self._lines_to_blocks(lines)
        return ParsedDocument(blocks=blocks, source=source)

    def _page_lines(self, page) -> list[_Line]:
        """抽一页的正文行(骨架:先不做表格、不做去重)。"""
        out: list[_Line] = []
        for ln in page.extract_text_lines():
            text = ln["text"].strip()
            if not text:
                continue
            out.append(self._line_signals(ln, text))
        return out

    def _line_signals(self, ln: dict, text: str) -> _Line:
        """从 extract_text_lines 的一行算派生信号。Task 2 用 chars 算 size/bold。"""
        return _Line(
            text=text,
            top=float(ln["top"]),
            size=0.0,   # Task 2 填
            bold=False,  # Task 2 填
            width=float(ln["x1"]) - float(ln["x0"]),
        )

    def _lines_to_blocks(self, lines: list[_Line]) -> list[Block]:
        """把行序列转 Block(骨架:全 TEXT,无标题分档)。Task 2 加标题分档。"""
        return [
            Block(text=ln.text, kind=BlockKind.TEXT, locator={"top": round(ln.top)})
            for ln in lines
        ]
