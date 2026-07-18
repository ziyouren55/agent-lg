"""纯文本解析：按空行分段，每段一个 TEXT block。

无标题结构 → 无 HEADING、无 CODE（纯 txt 不识别围栏）。即便无标题，切分层
也能在段落边界聚合，而非字符位置硬切。
"""
from __future__ import annotations

from pathlib import Path

from agent_lg.rag.parse.models import Block, BlockKind, ParsedDocument


class TextParser:
    """纯文本 Parser：空行分段，全 TEXT block。"""

    def parse(self, path: Path, *, source: str) -> ParsedDocument:
        text = path.read_text(encoding="utf-8")
        blocks: list[Block] = []
        lines = text.split("\n")
        buf: list[str] = []
        start_line = 0  # 当前段起始行（0-indexed，emit 时 +1 转 1-indexed）
        for i, line in enumerate(lines):
            if line.strip() == "":
                if buf:
                    blocks.append(
                        Block(
                            text="\n".join(buf),
                            kind=BlockKind.TEXT,
                            locator={"line": start_line + 1},
                        )
                    )
                    buf = []
            else:
                if not buf:
                    start_line = i
                buf.append(line)
        if buf:
            blocks.append(
                Block(
                    text="\n".join(buf),
                    kind=BlockKind.TEXT,
                    locator={"line": start_line + 1},
                )
            )
        return ParsedDocument(blocks=blocks, source=source)
