"""pdf 解析:PyMuPDF4LLM Layout 版面分类恢复标题,Layout table box 压平。

范围(见 spec §1,YAGNI):只做有文本层 pdf。无文本层页由 Layout 自然产出 0
正文 box,不产 Block。OCR/扫描件不做;图片/公式丢弃。

判断单位是「版面元素类别」(boxclass),不再是字号。跨页页眉检测(§3.4)与
heading_ratio 降级护栏(§3.5)在 _items_to_blocks 上层组合。
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import fitz
import pymupdf4llm
from pymupdf4llm.helpers.document_layout import parse_document

from agent_lg.rag.parse.models import Block, BlockKind, ParsedDocument

_logger = logging.getLogger(__name__)

pymupdf4llm.use_layout(True)  # 激活 Layout 模式(禁用旧字号启发式);进程级幂等

# boxclass 分类(spec §3.2)
_HEADING_CLASSES = {"section-header", "title"}
_TEXT_CLASSES = {"text", "list-item", "caption", "footnote"}
_DROP_CLASSES = {"page-header", "page-footer", "picture", "formula"}


def _flatten_table(rows: list[list[str | None]]) -> str:
    """表格压平成 TEXT:单元格 None→'',' | ' 连接,行 '\\n';全空→''(跳过)。"""
    out_rows: list[str] = []
    any_cell = False
    for row in rows:
        cells = [(c or "").strip() for c in row]
        if any(cells):
            any_cell = True
        out_rows.append(" | ".join(cells))
    if not any_cell:
        return ""
    return "\n".join(out_rows).strip()


def _box_text(box) -> str:
    """从 Layout box 的 textlines→spans 拼文本(文本在 span['text'])。"""
    parts: list[str] = []
    for tl in (box.textlines or []):
        for span in tl.get("spans", []):
            parts.append(span.get("text", ""))
    return "".join(parts).strip()


@dataclass
class _LayoutItem:
    """一个版面元素的中间形态。kind ∈ heading/text/table/drop。"""

    kind: str
    text: str
    level: int
    page: int
    top: float


def _classify_box(box, page_index: int) -> _LayoutItem:
    """单 box → 中间项(纯函数)。未知 boxclass 保守归 text(不丢内容、不崩)。"""
    cls = box.boxclass
    top = float(box.y0)
    if cls == "table":
        rows = box.table.get("extract") if box.table else None
        flat = _flatten_table(rows) if rows else ""
        # 空表压平为 "" → 标记 drop(不产 Block)
        kind = "table" if flat else "drop"
        return _LayoutItem(kind=kind, text=flat, level=0, page=page_index, top=top)
    if cls in _DROP_CLASSES:
        return _LayoutItem(kind="drop", text="", level=0, page=page_index, top=top)
    text = _box_text(box)
    if not text:
        return _LayoutItem(kind="drop", text="", level=0, page=page_index, top=top)
    if cls in _HEADING_CLASSES:
        level = box.header_level or 1  # header_level 0/None → 1
        return _LayoutItem(kind="heading", text=text, level=level, page=page_index, top=top)
    # text / list-item / caption / footnote / 未知 → 正文
    return _LayoutItem(kind="text", text=text, level=0, page=page_index, top=top)


_HEADER_REPEAT_MIN = 3  # 归一化标题文本在 ≥N 个不同页作为 heading 出现 → 判为重复页眉


def _norm(text: str) -> str:
    """归一化:strip + 折叠内部连续空白为单空格。"""
    return re.sub(r"\s+", " ", text).strip()


def _drop_repeated_headers(
    items: list[_LayoutItem], min_pages: int = _HEADER_REPEAT_MIN
) -> list[_LayoutItem]:
    """跨页重复的 heading 判为页眉,kind 改 'drop'。按【不同页】计数,非出现次数。"""
    pages_by_text: dict[str, set[int]] = defaultdict(set)
    for it in items:
        if it.kind == "heading":
            pages_by_text[_norm(it.text)].add(it.page)
    repeated = {t for t, pages in pages_by_text.items() if len(pages) >= min_pages}
    if not repeated:
        return items
    out: list[_LayoutItem] = []
    for it in items:
        if it.kind == "heading" and _norm(it.text) in repeated:
            out.append(_LayoutItem(kind="drop", text="", level=0,
                                   page=it.page, top=it.top))
        else:
            out.append(it)
    return out


_DEGRADE_HEADING_RATIO = 0.4  # heading 占比超此值 → 判 Layout 不可信,整篇降级纯 TEXT
_DEGRADE_MIN_BOXES = 8  # 短文档保护:kept box 数 < 此值时不降级,避免误伤正常小 pdf


def _degrade_if_untrustworthy(
    items: list[_LayoutItem], source: str,
    threshold: float = _DEGRADE_HEADING_RATIO,
) -> list[_LayoutItem]:
    """heading 占比超阈值 → 所有 heading 降级为 text(section 自然为空)。仅改 kind。"""
    kept = [it for it in items if it.kind != "drop"]
    if not kept:
        return items
    # 短文档保护:box 数不足时,无论 ratio 多高都不降级(崩坏文档通常 box 数很多)
    if len(kept) < _DEGRADE_MIN_BOXES:
        return items
    n_heading = sum(1 for it in kept if it.kind == "heading")
    ratio = n_heading / len(kept)
    if ratio <= threshold:
        return items
    _logger.warning(
        "pdf %s heading_ratio %.2f > %.2f, degrade to plain TEXT",
        source, ratio, threshold,
    )
    return [
        _LayoutItem("text", it.text, 0, it.page, it.top) if it.kind == "heading" else it
        for it in items
    ]


def _items_to_blocks(items: list[_LayoutItem]) -> list[Block]:
    """中间项 → Block 列表(纯函数)。Task 3/4 在调用前对 items 做检测/降级处理。"""
    blocks: list[Block] = []
    for it in items:
        if it.kind == "drop":
            continue
        loc = {"page": it.page + 1, "top": round(it.top)}
        if it.kind == "heading":
            blocks.append(Block(text=it.text, kind=BlockKind.HEADING,
                                level=it.level, locator=loc))
        else:  # text / table
            blocks.append(Block(text=it.text, kind=BlockKind.TEXT, locator=loc))
    return blocks


class PdfParser:
    """pdf Parser:Layout 版面分类→HEADING/TEXT,表格压平→TEXT,页眉页脚/图片/公式丢弃。"""

    def parse(self, path: Path, *, source: str) -> ParsedDocument:
        try:
            parsed = parse_document(fitz.open(str(path)), force_text=True)
        except Exception as exc:  # noqa: BLE001
            _logger.warning("failed to parse pdf %s: %s", source, exc)
            return ParsedDocument(blocks=[], source=source)

        items: list[_LayoutItem] = []
        for pi, page in enumerate(parsed.pages):
            for box in page.boxes:
                items.append(_classify_box(box, pi))

        items = _drop_repeated_headers(items)
        items = _degrade_if_untrustworthy(items, source)
        blocks = _items_to_blocks(items)
        return ParsedDocument(blocks=blocks, source=source)
