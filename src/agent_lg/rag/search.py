"""检索入口 + 独立 CLI。

面向消费者的检索入口 search():三个入口(doc_search / 本 CLI / 未来前端)都调它。
CLI 与 python -m agent_lg.rag.build 对称,零 REPL 依赖,独立测召回。
CLI 输出人类可读(编号 + source · section + score + 正文摘要),不是给 LLM
的 markdown —— 那是 doc_search 的事。
"""

from __future__ import annotations

import argparse
import sys

from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.service import build_retriever
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import MetadataFilter


def search(
    query: str,
    *,
    top_k: int | None = None,
    where: MetadataFilter | None = None,
    settings: RagSettings | None = None,
) -> list[RetrievedChunk]:
    """面向消费者的检索入口。三个入口都调它。settings 可注入(测试喂 fake)。"""
    settings = settings or RagSettings()
    retriever = build_retriever(settings)
    return retriever.retrieve(query, top_k=top_k, where=where)


def _format_result(index: int, chunk: RetrievedChunk, *, reranked: bool = False) -> str:
    """单条命中的人类可读格式。

    - 融合路径(fused_score 有值):显 RRF 融合分(真实排序键)+ 腿来源(命中哪些腿、
      各腿名次,1-based)。数字与排序一致,不再拿不可比的原始腿分误导。
    - 纯 dense / 无融合(fused_score=None):老 (score=…) 格式,行为不变。

    reranked 是命中数那行的整体标注(main 负责),单条格式不随它变——保留形参是
    让调用方无需分支即可统一传参。
    """
    header = f"[{index}] {chunk.source}"
    if chunk.section:
        header += f" · {chunk.section}"
    if chunk.fused_score is not None:
        header += f"  (rrf={chunk.fused_score:.4f})"
        if chunk.leg_ranks:
            # {dense:2, bm25:0} → "bm25 #1, dense #3"(按腿名排序,名次转 1-based)
            legs = ", ".join(
                f"{name} #{rank + 1}" for name, rank in sorted(chunk.leg_ranks.items())
            )
            header += f"  ← {legs}"
    else:
        header += f"  (score={chunk.score:.4f})"  # 纯 dense 老格式,不变
    body = chunk.text.strip()
    if len(body) > 300:
        body = body[:300] + "…"
    return f"{header}\n{body}"


def main() -> int:
    """独立 CLI:python -m agent_lg.rag.search "query" [--top-k N] [--source-prefix PREFIX] [--section-prefix PREFIX]。"""
    parser = argparse.ArgumentParser(description="检索本地文档向量索引")
    parser.add_argument("query", help="自然语言查询")
    parser.add_argument(
        "--top-k", type=int, default=None, help="返回结果数,默认走 RAG_TOP_K"
    )
    parser.add_argument(
        "--source-prefix", default=None, help="只检索 source 以此目录前缀开头的文档"
    )
    parser.add_argument(
        "--section-prefix", default=None, help="只检索 section 以此标题前缀开头的块"
    )
    args = parser.parse_args()

    settings = RagSettings()
    try:
        where = MetadataFilter(
            source_prefix=args.source_prefix, section_prefix=args.section_prefix
        )
        results = search(args.query, top_k=args.top_k, where=where, settings=settings)
    finally:
        from agent_lg.rag.store import close_qdrant_clients

        close_qdrant_clients()

    if not results:
        print("未找到相关文档。")
        return 0

    print(f"🔍 命中 {len(results)} 条:\n")
    # rerank 开时最终顺序由 reranker 决定;下方 rrf/名次是喂 rerank 前的融合阶段诊断。
    reranked = settings.rerank_enabled
    if reranked:
        print("⚠️ 已 rerank 重排,顺序由 reranker 决定;下方 rrf/名次为融合阶段诊断\n")
    for i, chunk in enumerate(results, 1):
        print(_format_result(i, chunk, reranked=reranked))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
