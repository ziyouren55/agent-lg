"""集中装配工厂。

规划里"随时切换 DB/embedding"的唯一开关点。build 与 search 共用此装配 →
保证建库/查库用同一套 embedding(否则向量对不上,检索全错)。

现在每个分发点只一条分支(openai / chroma);未来按 settings 加 backend
字段分发,不预写不存在后端的分支(YAGNI)。
"""

from __future__ import annotations

import logging
from pathlib import Path

from agent_lg.llm.factory import create_chat_model
from agent_lg.rag.embedding import Embedder, OpenAIEmbedder
from agent_lg.rag.parse.base import Parser
from agent_lg.rag.parse.docx import DocxParser
from agent_lg.rag.parse.markdown import MarkdownParser
from agent_lg.rag.parse.pdf import PdfParser
from agent_lg.rag.parse.text import TextParser
from agent_lg.rag.pipeline import Retriever
from agent_lg.rag.rerank.base import Reranker
from agent_lg.rag.rerank.llm import LLMReranker
from agent_lg.rag.rewrite.base import QueryRewriter
from agent_lg.rag.rewrite.multi_query import MultiQueryRewriter
from agent_lg.rag.rewrite.normalize import NormalizeRewriter
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.sparse.analyzer import Analyzer, JiebaAnalyzer, WhitespaceAnalyzer
from agent_lg.rag.sparse.base import SparseRetriever
from agent_lg.rag.split.base import Splitter
from agent_lg.rag.split.block_aware import BlockAwareSplitter
from agent_lg.rag.store import ChromaStore, VectorStore

_logger = logging.getLogger(__name__)


def build_embedder(settings: RagSettings) -> Embedder:
    # 现在只 openai 一条分支;未来按 settings.embedding_backend 分发。
    return OpenAIEmbedder(settings)


def build_parser(path: Path) -> Parser:
    """按扩展名选 Parser。换格式支持 = 这里加分支。"""
    suffix = path.suffix.lower()
    if suffix in (".md", ".markdown"):
        return MarkdownParser()
    if suffix == ".docx":
        return DocxParser()
    if suffix == ".pdf":
        return PdfParser()
    return TextParser()  # .txt 及其他文本兜底


def build_splitter(settings: RagSettings) -> Splitter:
    """装配切分器。切分策略选择的单一开关点（未来按 settings 加策略分发）。"""
    return BlockAwareSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )


def build_store(settings: RagSettings, *, fresh: bool = False) -> VectorStore:
    if settings.store_backend == "qdrant":
        from agent_lg.rag.store import QdrantStore

        return QdrantStore(settings, fresh=fresh, with_sparse=settings.hybrid_enabled)
    return ChromaStore(settings, fresh=fresh)


def build_reranker(settings: RagSettings) -> Reranker | None:
    """按 settings 装配 reranker。关(默认)→ None。换实现 = 加 backend 分支。"""
    if not settings.rerank_enabled:
        return None
    # 现在只 llm 一条分支;未来 cross-encoder / api reranker 加分支。
    return LLMReranker(create_chat_model(), timeout_sec=settings.rerank_timeout_sec)


def build_retriever(settings: RagSettings) -> Retriever:
    """装配一个可查的 Retriever。三个入口 + (间接)indexer 都走这里。"""
    reranker = build_reranker(settings)
    # rerank 开时传召回宽度(宽召回→精排→收窄);关时 None(窄召回,行为不变)。
    rerank_fetch_k = settings.rerank_top_n if reranker is not None else None
    return Retriever(
        embedder=build_embedder(settings),
        store=build_store(settings, fresh=False),
        top_k=settings.top_k,
        reranker=reranker,
        rerank_fetch_k=rerank_fetch_k,
        rewriter=build_query_rewriter(settings),
        sparse=build_sparse_retriever(settings),
        sparse_top_k=settings.sparse_top_k,
    )


def build_query_rewriter(settings: RagSettings) -> QueryRewriter | None:
    """按 settings 装配 query rewriter。关(默认)→ None。换策略 = 加分支。"""
    if not settings.query_rewrite_enabled:
        return None
    if settings.rewrite_strategy == "multi_query":
        return MultiQueryRewriter(create_chat_model(), count=settings.multi_query_count)
    # 默认 normalize;未来 decomposition/step_back/hyde/self_query 加分支。
    return NormalizeRewriter(create_chat_model())


def build_analyzer(settings: RagSettings) -> Analyzer:
    """默认 JiebaAnalyzer;jieba 缺失记 warning 退 WhitespaceAnalyzer(降级不崩)。"""
    try:
        return JiebaAnalyzer()
    except ImportError:
        _logger.warning(
            "jieba 未安装,sparse 分词退到 WhitespaceAnalyzer(中文召回弱)。"
            "运行 `uv add jieba` 安装。"
        )
        return WhitespaceAnalyzer()


def build_sparse_retriever(
    settings: RagSettings, *, analyzer: Analyzer | None = None
) -> SparseRetriever | None:
    """按 settings 装配 sparse retriever。关(默认)→ None。换后端 = 加分支。"""
    if not settings.hybrid_enabled:
        return None
    analyzer = analyzer or build_analyzer(settings)
    if settings.store_backend == "qdrant":
        from agent_lg.rag.sparse.qdrant_sparse import QdrantSparseRetriever

        return QdrantSparseRetriever(settings, analyzer=analyzer)
    from agent_lg.rag.sparse.bm25_store import ChromaSparseRetriever

    return ChromaSparseRetriever(settings, analyzer=analyzer)
