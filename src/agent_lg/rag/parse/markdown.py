"""Markdown 解析：按行扫描的状态机。

不复用 MarkdownHeaderTextSplitter——它按标题切并合并正文，拿不到"代码块作为
独立块"的粒度，也不吐行号。自己扫行，状态机规则见 spec（围栏边界坑逐条定死）。

已知局限：只认反引号围栏，~~~ 波浪线围栏不识别（当前库文档均用反引号）。
"""
from __future__ import annotations

import re
from pathlib import Path

from agent_lg.rag.parse.models import Block, BlockKind, ParsedDocument

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE_RE = re.compile(r"^(`{3,})")  # 开/闭围栏：≥3 反引号开头


class MarkdownParser:
    """Markdown Parser：标题 / 反引号代码围栏 / 空行分段。"""

    def parse(self, path: Path, *, source: str) -> ParsedDocument:
        text = path.read_text(encoding="utf-8")
        blocks: list[Block] = []
        lines = text.split("\n")

        text_buf: list[str] = []
        text_start = 0

        def flush_text() -> None:
            nonlocal text_buf
            if text_buf:
                blocks.append(
                    Block(
                        text="\n".join(text_buf),
                        kind=BlockKind.TEXT,
                        locator={"line": text_start + 1},
                    )
                )
                text_buf = []

        i = 0
        n = len(lines)
        while i < n:
            line = lines[i]
            stripped = line.strip()

            fence = _FENCE_RE.match(stripped)
            if fence:
                # 进入围栏：收口在建 TEXT，记开围栏反引号数
                flush_text()
                open_ticks = len(fence.group(1))
                code_lines = [line]
                fence_start = i
                i += 1
                closed = False
                while i < n:
                    inner = lines[i]
                    inner_stripped = inner.strip()
                    # 闭合围栏：≥open_ticks 反引号且无其他内容
                    if (
                        inner_stripped
                        and set(inner_stripped) == {"`"}
                        and len(inner_stripped) >= open_ticks
                    ):
                        code_lines.append(inner)
                        i += 1
                        closed = True
                        break
                    code_lines.append(inner)
                    i += 1
                # closed 与否都收口（未闭合到 EOF 也成一个 CODE block）
                _ = closed
                blocks.append(
                    Block(
                        text="\n".join(code_lines),
                        kind=BlockKind.CODE,
                        locator={"line": fence_start + 1},
                    )
                )
                continue

            heading = _HEADING_RE.match(stripped)
            if heading:
                flush_text()
                blocks.append(
                    Block(
                        text=heading.group(2).strip(),
                        kind=BlockKind.HEADING,
                        level=len(heading.group(1)),
                        locator={"line": i + 1},
                    )
                )
                i += 1
                continue

            if stripped == "":
                flush_text()
            else:
                if not text_buf:
                    text_start = i
                text_buf.append(line)
            i += 1

        flush_text()
        return ParsedDocument(blocks=blocks, source=source)
