"""Markdown 切分:header 切 + 超长二次切。

策略:先用 MarkdownHeaderTextSplitter 按 # / ## / ### 切出语义完整段,
长度超过 chunk_size 的段再用 RecursiveCharacterTextSplitter 二次切。

二次切的 separators 优先级:代码块边界(\\n```) > 段落(\\n\\n) > 行 > 空格 > 字符。
保证长 section 内的代码块尽量不被拦腰切。
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


@dataclass(frozen=True)
class Chunk:
    """一个可索引的最小文档片段。

    text:    chunk 正文(也是默认 embedding 的输入)
    section: "h1 > h2 > h3" 标题路径,无标题时空串
    source:  文件相对路径(从 build --source 根目录算起)
    """

    text: str
    section: str
    source: str


def split_markdown(
    text: str,
    source: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """按 markdown header 切,超长 section 再二次切。

    返回 Chunk 列表,顺序与原文一致。
    """
    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=_HEADERS)
    fallback = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n```", "\n\n", "\n", " ", ""],
    )

    docs = header_splitter.split_text(text)
    chunks: list[Chunk] = []
    for doc in docs:
        section = " > ".join(
            doc.metadata[k] for k in ("h1", "h2", "h3") if doc.metadata.get(k)
        )
        if len(doc.page_content) <= chunk_size:
            chunks.append(
                Chunk(text=doc.page_content, section=section, source=source)
            )
        else:
            for sub in fallback.split_text(doc.page_content):
                chunks.append(Chunk(text=sub, section=section, source=source))
    return chunks
