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
    score: float  # 相似度,越大越近。由 store 实现保证方向(见 store.py score 契约)。
    # 融合诊断(默认 None → 纯 dense/无融合路径完全不受影响):
    fused_score: float | None = None  # RRF 累加分,融合后的真实排序键
    leg_ranks: dict[str, int] | None = None  # {腿名: 该 chunk 在该腿的最佳名次(0-based)}
