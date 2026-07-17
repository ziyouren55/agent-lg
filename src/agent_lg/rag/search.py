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


def _format_result(index: int, chunk: RetrievedChunk) -> str:
    header = f"[{index}] {chunk.source}"
    if chunk.section:
        header += f" · {chunk.section}"
    header += f"  (score={chunk.score:.4f})"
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

    try:
        where = MetadataFilter(
            source_prefix=args.source_prefix, section_prefix=args.section_prefix
        )
        results = search(args.query, top_k=args.top_k, where=where)
    finally:
        from agent_lg.rag.store import close_qdrant_clients

        close_qdrant_clients()

    if not results:
        print("未找到相关文档。")
        return 0

    print(f"🔍 命中 {len(results)} 条:\n")
    for i, chunk in enumerate(results, 1):
        print(_format_result(i, chunk))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
