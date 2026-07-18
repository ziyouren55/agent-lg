"""解析层中间形态。

所有格式的最小公共结构——线性有序块。非线性格式（excel/ppt）在各自 Parser
内部压平成线性块，复杂度关在 Parser 里，中间层永不加字段。
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class BlockKind(str, Enum):
    """块类型。三类够解决当前痛点（代码保护 + 标题语义切）；列表/表格/引用等
    本轮都归 TEXT，未来真需区分再加枚举值。"""

    HEADING = "heading"
    TEXT = "text"
    CODE = "code"


class Block(BaseModel):
    """解析后的一个结构块。所有格式的最小公共单元。"""

    text: str  # 块的文本内容
    kind: BlockKind  # 切分层据此保护代码块 / 识别标题边界
    level: int | None = None  # 标题层级（HEADING 时：md 1~6，docx Heading 1~9/Title=1，pdf 字号分档 1~N）；非标题为 None
    locator: dict[str, object] = Field(default_factory=dict)
    # 定位信息，各格式填各自的（md: {"line": N}）。本轮留位，无消费方（Future: 命中跳原文）。


class ParsedDocument(BaseModel):
    """一个文件解析后的完整产物。"""

    blocks: list[Block]
    source: str  # 文件相对路径（沿用现 Chunk.source 语义）
