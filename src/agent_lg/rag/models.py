"""RAG core 结构化类型。

检索能力的自然边界是结构化结果;给 LLM 看的 markdown 格式是消费者的事,
不泄进 core。未来评测工具也直接消费 list[RetrievedChunk],不解析 markdown。
"""

from __future__ import annotations

from pydantic import BaseModel


class RetrievedChunk(BaseModel):
    """一条检索命中。core 返回结构化对象,格式化归消费者。"""

    source: str  # 源文件相对路径
    section: str  # 章节标题路径(可空 "")
    text: str  # 片段正文
    score: float  # store 返回的相关度/距离原值
    # 语义:当前 Chroma 是 distance(越小越近);字段名保持中立,
    # 消费者/评测按需解读,core 不擅自转换。
