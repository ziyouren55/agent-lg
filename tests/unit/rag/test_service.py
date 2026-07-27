"""service 装配工厂单测——装出的对象类型/配置正确。

不调真 API(OpenAIEmbedder 构造只 new OpenAIEmbeddings,不发请求;
ChromaStore 构造只开本地 Chroma 目录)。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.rag.embedding import Embedder, OpenAIEmbedder
from agent_lg.rag.pipeline import Retriever
from agent_lg.rag.service import build_embedder, build_retriever, build_store
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import ChromaStore, VectorStore


@pytest.fixture
def rag_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RagSettings:
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.setenv("RAG_TOP_K", "7")
    monkeypatch.chdir(tmp_path)
    return RagSettings()


class TestServiceFactory:
    def test_build_embedder_returns_openai_embedder(
        self, rag_settings: RagSettings
    ) -> None:
        emb = build_embedder(rag_settings)
        assert isinstance(emb, OpenAIEmbedder)
        assert isinstance(emb, Embedder)

    def test_build_store_returns_chroma_store(
        self, rag_settings: RagSettings
    ) -> None:
        store = build_store(rag_settings)
        assert isinstance(store, ChromaStore)
        assert isinstance(store, VectorStore)

    def test_build_retriever_wires_embedder_store_topk(
        self, rag_settings: RagSettings
    ) -> None:
        r = build_retriever(rag_settings)
        assert isinstance(r, Retriever)
        # top_k 来自 settings(RAG_TOP_K=7)
        assert r._top_k == 7
        assert isinstance(r._embedder, OpenAIEmbedder)
        assert isinstance(r._store, ChromaStore)
        # rerank 默认关 → 无 reranker、无扩召回(窄召回,行为不变)
        assert r._reranker is None
        assert r._rerank_fetch_k is None

    def test_build_retriever_wires_rerank_fetch_k_when_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # rerank 开时,build_retriever 把 rerank_top_n 接成 Retriever 的召回宽度
        monkeypatch.setattr(
            "agent_lg.rag.service.create_chat_model", lambda: object()
        )
        settings = RagSettings(
            embedding_base_url="https://x.com/v1",
            embedding_api_key="sk-x",
            rerank_enabled=True,
            rerank_top_n=25,
        )
        r = build_retriever(settings)
        assert r._reranker is not None
        assert r._rerank_fetch_k == 25  # 宽召回宽度接线正确

    def test_build_store_returns_qdrant_store_when_backend_qdrant(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
        monkeypatch.setenv("RAG_STORE_BACKEND", "qdrant")
        monkeypatch.setenv("RAG_QDRANT_PATH", str(tmp_path / ".qdrant"))
        monkeypatch.setenv("RAG_EMBEDDING_DIM", "3")
        monkeypatch.chdir(tmp_path)
        from agent_lg.rag.service import build_store
        from agent_lg.rag.store import QdrantStore, VectorStore

        store = build_store(RagSettings())
        assert isinstance(store, QdrantStore)
        assert isinstance(store, VectorStore)


class TestBuildReranker:
    def test_build_reranker_disabled_returns_none(self) -> None:
        from agent_lg.rag.service import build_reranker

        settings = RagSettings(
            embedding_base_url="https://x.com/v1",
            embedding_api_key="sk-x",
            rerank_enabled=False,
        )
        assert build_reranker(settings) is None

    def test_build_reranker_llm_backend(self, monkeypatch) -> None:
        from agent_lg.rag.rerank.llm import LLMReranker
        from agent_lg.rag.service import build_reranker

        # patch create_chat_model 避免真起 LLM client
        monkeypatch.setattr(
            "agent_lg.rag.service.create_chat_model", lambda: object()
        )
        settings = RagSettings(
            embedding_base_url="https://x.com/v1",
            embedding_api_key="sk-x",
            rerank_enabled=True,
        )
        r = build_reranker(settings)
        assert isinstance(r, LLMReranker)

    def test_build_reranker_wires_timeout_from_settings(self, monkeypatch) -> None:
        """build_reranker 把 settings.rerank_timeout_sec 透传到 LLMReranker。"""
        from agent_lg.rag.service import build_reranker

        monkeypatch.setattr(
            "agent_lg.rag.service.create_chat_model", lambda: object()
        )
        settings = RagSettings(
            embedding_base_url="https://x.com/v1",
            embedding_api_key="sk-x",
            rerank_enabled=True,
            rerank_timeout_sec=12.5,
        )
        r = build_reranker(settings)
        assert r._timeout_sec == 12.5  # 超时接线正确(对齐 _rerank_fetch_k 断言风格)


class TestBuildQueryRewriter:
    def test_disabled_returns_none(self) -> None:
        from agent_lg.rag.service import build_query_rewriter
        settings = RagSettings(
            embedding_base_url="https://x.com/v1", embedding_api_key="sk-x",
            query_rewrite_enabled=False,
        )
        assert build_query_rewriter(settings) is None

    def test_normalize_strategy(self, monkeypatch) -> None:
        from agent_lg.rag.rewrite.normalize import NormalizeRewriter
        from agent_lg.rag.service import build_query_rewriter
        monkeypatch.setattr("agent_lg.rag.service.create_chat_model", lambda: object())
        settings = RagSettings(
            embedding_base_url="https://x.com/v1", embedding_api_key="sk-x",
            query_rewrite_enabled=True, rewrite_strategy="normalize",
        )
        assert isinstance(build_query_rewriter(settings), NormalizeRewriter)

    def test_multi_query_strategy(self, monkeypatch) -> None:
        from agent_lg.rag.rewrite.multi_query import MultiQueryRewriter
        from agent_lg.rag.service import build_query_rewriter
        monkeypatch.setattr("agent_lg.rag.service.create_chat_model", lambda: object())
        settings = RagSettings(
            embedding_base_url="https://x.com/v1", embedding_api_key="sk-x",
            query_rewrite_enabled=True, rewrite_strategy="multi_query",
            multi_query_count=4,
        )
        r = build_query_rewriter(settings)
        assert isinstance(r, MultiQueryRewriter)
        assert r._count == 4


class TestBuildParserAndSplitter:
    def test_build_parser_md(self, monkeypatch) -> None:
        from pathlib import Path

        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
        from agent_lg.rag.parse.docx import DocxParser
        from agent_lg.rag.parse.markdown import MarkdownParser
        from agent_lg.rag.parse.text import TextParser
        from agent_lg.rag.service import build_parser

        assert isinstance(build_parser(Path("a.md")), MarkdownParser)
        assert isinstance(build_parser(Path("a.markdown")), MarkdownParser)
        assert isinstance(build_parser(Path("a.txt")), TextParser)
        assert isinstance(build_parser(Path("a.log")), TextParser)  # 兜底
        assert isinstance(build_parser(Path("a.docx")), DocxParser)
        from agent_lg.rag.parse.pdf import PdfParser
        assert isinstance(build_parser(Path("a.pdf")), PdfParser)

    def test_build_splitter_injects_settings(self, monkeypatch) -> None:
        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
        monkeypatch.setenv("RAG_CHUNK_SIZE", "256")
        monkeypatch.setenv("RAG_CHUNK_OVERLAP", "30")
        from agent_lg.rag.settings import RagSettings
        from agent_lg.rag.split.base import Splitter
        from agent_lg.rag.service import build_splitter

        splitter = build_splitter(RagSettings())
        assert isinstance(splitter, Splitter)
        assert splitter._chunk_size == 256
        assert splitter._chunk_overlap == 30


# ── build_analyzer / build_sparse_retriever ──────────────────────────────────


def test_build_analyzer_defaults_jieba(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "http://x")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "k")
    from agent_lg.rag.service import build_analyzer
    from agent_lg.rag.settings import RagSettings
    from agent_lg.rag.sparse.analyzer import JiebaAnalyzer

    assert isinstance(build_analyzer(RagSettings()), JiebaAnalyzer)


def test_build_analyzer_falls_back_when_jieba_missing(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "http://x")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "k")
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name == "jieba":
            raise ImportError("no jieba")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from agent_lg.rag.service import build_analyzer
    from agent_lg.rag.settings import RagSettings
    from agent_lg.rag.sparse.analyzer import WhitespaceAnalyzer

    assert isinstance(build_analyzer(RagSettings()), WhitespaceAnalyzer)


def test_build_sparse_retriever_disabled_returns_none(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "http://x")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "k")
    from agent_lg.rag.service import build_sparse_retriever
    from agent_lg.rag.settings import RagSettings

    assert build_sparse_retriever(RagSettings(hybrid_enabled=False)) is None


def test_build_sparse_retriever_chroma(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "http://x")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "k")
    from agent_lg.rag.service import build_sparse_retriever
    from agent_lg.rag.settings import RagSettings
    from agent_lg.rag.sparse.bm25_store import ChromaSparseRetriever

    s = RagSettings(hybrid_enabled=True, store_backend="chroma", bm25_path=tmp_path / "b")
    assert isinstance(build_sparse_retriever(s), ChromaSparseRetriever)


def test_build_sparse_retriever_qdrant(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "http://x")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "k")
    from agent_lg.rag.service import build_sparse_retriever
    from agent_lg.rag.settings import RagSettings
    from agent_lg.rag.sparse.qdrant_sparse import QdrantSparseRetriever

    s = RagSettings(hybrid_enabled=True, store_backend="qdrant", qdrant_path=tmp_path / "q")
    assert isinstance(build_sparse_retriever(s), QdrantSparseRetriever)
