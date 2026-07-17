"""RRF(Reciprocal Rank Fusion)纯函数:多组检索结果融合去重。

只用排名不用原始分数——multi-query 各变体 embed 分数尺度漂移,取 max/加权会偏。
multi-query / 未来 decomposition/step-back/hybrid 共用此融合层。
"""
from __future__ import annotations

from agent_lg.rag.models import RetrievedChunk


def _key(chunk: RetrievedChunk) -> tuple[str, str]:
    """去重标识:source + section(与 chunk 粒度一致)。"""
    return (chunk.source, chunk.section)


def rrf_fuse(
    ranked_lists: list[list[RetrievedChunk]], *, rrf_k: int = 60
) -> list[RetrievedChunk]:
    """按 RRF 融合多组 ranked 结果。同一 chunk 跨组累加 1/(rrf_k+rank),降序输出。

    单组输入等价原序透传(N=1 退化)。去重按 source+section,保留首次遇到的 chunk。
    """
    scores: dict[tuple[str, str], float] = {}
    first_seen: dict[tuple[str, str], RetrievedChunk] = {}
    for lst in ranked_lists:
        for rank, chunk in enumerate(lst):
            k = _key(chunk)
            scores[k] = scores.get(k, 0.0) + 1.0 / (rrf_k + rank)
            if k not in first_seen:
                first_seen[k] = chunk
    ordered = sorted(scores, key=lambda k: scores[k], reverse=True)
    return [first_seen[k] for k in ordered]
