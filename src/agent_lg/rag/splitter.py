"""Chunk 数据模型定义。

Chunk 是可索引的最小文档片段，包含文本内容、标题路径和源文件信息。
"""

from __future__ import annotations

from dataclasses import dataclass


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
