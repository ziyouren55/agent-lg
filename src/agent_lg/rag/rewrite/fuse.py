"""RRF(Reciprocal Rank Fusion)纯函数:多组检索结果融合去重。

只用排名不用原始分数——multi-query 各变体 embed 分数尺度漂移,取 max/加权会偏。
multi-query / 未来 decomposition/step-back/hybrid 共用此融合层。
"""
from __future__ import annotations

from agent_lg.rag.models import RetrievedChunk


def _key(chunk: RetrievedChunk) -> tuple[str, str, str]:
    """去重标识:source + section + text(chunk 级唯一)。

    不能只用 (source, section):长 section 被切分层切成多个子 chunk 时它们
    source+section 恒等,只用这两维会把同章节的不同 chunk 误折叠成一条(丢结果)。
    text 是 chunk 正文,同章节不同子 chunk 的 text 必不同 → 键在 chunk 粒度唯一。
    (评测层 match_mode=source 是评测自己的归约口径,与检索层 chunk 去重无关。)
    """
    return (chunk.source, chunk.section, chunk.text)


def rrf_fuse(
    ranked_lists: list[list[RetrievedChunk]],
    *,
    rrf_k: int = 60,
    leg_names: list[str] | None = None,
) -> list[RetrievedChunk]:
    """按 RRF 融合多组 ranked 结果。同一 chunk 跨组累加 1/(rrf_k+rank),降序输出。

    单组输入等价原序透传(N=1 退化)。去重按 source+section+text(chunk 级唯一),
    保留首次遇到的 chunk。

    leg_names 与 ranked_lists 等长,标注每腿语义名(如 dense/bm25);不传时用
    leg0/leg1... 兜底,长度不匹配时按索引兜底(防御,不崩)。输出的 chunk 带
    fused_score(RRF 累加分,真实排序键)与 leg_ranks({腿名: 该 chunk 在该腿的最佳
    (最小)rank});同名腿(multi-query 多条 dense)天然合并成最小 rank。
    """
    scores: dict[tuple[str, str, str], float] = {}
    first_seen: dict[tuple[str, str, str], RetrievedChunk] = {}
    # 每个 key 在每个腿名下的最佳(最小)rank;同名腿取 min 合并。
    leg_ranks_acc: dict[tuple[str, str, str], dict[str, int]] = {}
    for i, lst in enumerate(ranked_lists):
        name = leg_names[i] if leg_names is not None and i < len(leg_names) else f"leg{i}"
        for rank, chunk in enumerate(lst):
            k = _key(chunk)
            scores[k] = scores.get(k, 0.0) + 1.0 / (rrf_k + rank)
            if k not in first_seen:
                first_seen[k] = chunk
            ranks = leg_ranks_acc.setdefault(k, {})
            prev = ranks.get(name)
            ranks[name] = rank if prev is None else min(prev, rank)
    ordered = sorted(scores, key=lambda k: scores[k], reverse=True)
    # 产出带诊断字段的新对象(不原地改 first_seen,保持 RetrievedChunk 语义清晰)。
    return [
        first_seen[k].model_copy(
            update={"fused_score": scores[k], "leg_ranks": dict(leg_ranks_acc[k])}
        )
        for k in ordered
    ]
