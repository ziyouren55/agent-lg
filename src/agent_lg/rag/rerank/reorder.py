"""rerank 降级纯函数:LLM 编号序列 → chunks 排列。任何畸形输入都退化成安全排列。"""
from __future__ import annotations

from agent_lg.rag.models import RetrievedChunk


def apply_order(
    chunks: list[RetrievedChunk], order: list[int]
) -> list[RetrievedChunk]:
    """按 order(0-based 索引序列)重排 chunks。

    降级规则(rerank 绝不劣化于不做):
    - 合法索引按 order 取到前面;漏掉的按原序补尾;越界/重复忽略;order 空→原样。
    输出恒为 chunks 的一个排列(长度不变,不丢不重)。
    """
    n = len(chunks)
    seen: set[int] = set()
    out: list[RetrievedChunk] = []
    for i in order:
        if 0 <= i < n and i not in seen:
            seen.add(i)
            out.append(chunks[i])
    for i in range(n):
        if i not in seen:
            out.append(chunks[i])
    return out
