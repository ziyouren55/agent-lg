"""pdf 解析:pdfplumber 逐页抽正文行,字号分档+加粗+行独占恢复标题,表格压平。

范围(见 spec §1,YAGNI):只做有文本层 pdf。OCR 不做;扫描件/图片型页(0 字符)
逐页跳过;图片丢弃;质量自检(乱序检测)独立下一轮。

关键坑(spec §3.4):表格文字同时出现在 extract_text_lines 和 find_tables,
需按表格 bbox 纵向区间从正文流排除,避免重复入库。
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pdfplumber

from agent_lg.rag.parse.models import Block, BlockKind, ParsedDocument

_logger = logging.getLogger(__name__)


def _mode(values: list[float]) -> float:
    """众数;并列取较大值(字号偏大更可能是标题信号,保守偏高)。

    前置条件:values 非空(调用方须先判空)。空列表会在 max() 抛 ValueError。
    """
    counts = Counter(values)
    top = max(counts.values())
    return max(v for v, n in counts.items() if n == top)


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2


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
        """从 extract_text_lines 的一行算派生信号:字号众数 + 是否加粗。"""
        chars = ln.get("chars") or []
        # size 为 None/0 的字符极罕见(数据异常),不参与字号众数——过滤掉更稳。
        sizes = [round(float(c["size"]), 1) for c in chars if c.get("size")]
        size = _mode(sizes) if sizes else 0.0
        bold_count = sum(1 for c in chars if "Bold" in (c.get("fontname") or ""))
        bold = bold_count * 2 > len(chars) if chars else False  # 过半加粗
        return _Line(
            text=text,
            top=float(ln["top"]),
            size=size,
            bold=bold,
            width=float(ln["x1"]) - float(ln["x0"]),
        )

    def _lines_to_blocks(self, lines: list[_Line]) -> list[Block]:
        """标题判定 + 全文级字号分档,产出 Block 序列。"""
        text_lines = [ln for ln in lines if not ln.is_table and ln.size > 0]
        base_size = _mode([ln.size for ln in text_lines]) if text_lines else 0.0
        base_width = _median([ln.width for ln in text_lines]) if text_lines else 0.0

        # 判为标题的行:size > base_size 且(bold 或 is_short)
        def is_heading(ln: _Line) -> bool:
            if ln.is_table or ln.size <= base_size:
                return False
            is_short = base_width > 0 and ln.width < base_width * 0.6
            return ln.bold or is_short

        heading_sizes = sorted(
            {ln.size for ln in lines if is_heading(ln)}, reverse=True
        )
        level_of = {s: i + 1 for i, s in enumerate(heading_sizes)}  # 最大→1

        blocks: list[Block] = []
        for ln in lines:
            loc = {"top": round(ln.top)}
            if ln.is_table:
                blocks.append(Block(text=ln.text, kind=BlockKind.TEXT, locator=loc))
            elif is_heading(ln):
                blocks.append(Block(text=ln.text, kind=BlockKind.HEADING,
                                    level=level_of[ln.size], locator=loc))
            else:
                blocks.append(Block(text=ln.text, kind=BlockKind.TEXT, locator=loc))
        return blocks
