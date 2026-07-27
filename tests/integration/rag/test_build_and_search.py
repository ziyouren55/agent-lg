"""真 Chroma + fake embedding 端到端验 build + 向量检索。

不调真实 embedding API:用 hash → 固定向量的 fake embedding。
LangChain 的 Embeddings 接口要求 embed_documents / embed_query。
"""

from __future__ import annotations

import hashlib
import importlib.util
import struct
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings


class FakeEmbeddings(Embeddings):
    """文本相同 → 向量相同;文本不同 → 向量不同。

    用 sha256 投影成固定 dim 维 float32 向量。dim 默认 64(够稳定排序,
    比 1536 快很多)。
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        # 把 32 字节 hash 重复到 dim*4 字节,按 float32 解出 dim 个值
        need_bytes = self.dim * 4
        raw = (h * (need_bytes // 32 + 1))[:need_bytes]
        return list(struct.unpack(f"{self.dim}f", raw))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


@pytest.fixture
def fake_rag_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """patch service 装配:store 用真 ChromaStore,embedder 用 FakeEmbeddings。

    build 和 search 都经 service 装配,patch 一处两边同源。
    """
    from agent_lg.rag import indexer as indexer_mod
    from agent_lg.rag import service as service_mod
    from agent_lg.rag.store import ChromaStore

    fake = FakeEmbeddings()

    class FakeEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return fake.embed_query(text)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return fake.embed_documents(texts)

    def _build_store(settings, *, fresh: bool = False):
        return ChromaStore(settings, fresh=fresh)

    def _build_embedder(settings):
        return FakeEmbedder()

    # indexer 直接 import 了 build_store/build_embedder → patch indexer 模块名
    monkeypatch.setattr(indexer_mod, "build_store", _build_store)
    monkeypatch.setattr(indexer_mod, "build_embedder", _build_embedder)
    # service.build_retriever 内部调本模块的 build_store/build_embedder → patch service 模块名
    monkeypatch.setattr(service_mod, "build_store", _build_store)
    monkeypatch.setattr(service_mod, "build_embedder", _build_embedder)
    return _build_embedder


@pytest.fixture
def rag_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)


class TestBuildAndSearch:
    def test_full_build_then_search_returns_hits(
        self, tmp_path: Path, rag_env, fake_rag_backend
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.rag.search import search

        (tmp_path / "a.md").write_text(
            "# Alpha\n\nAlpha document about apples.", encoding="utf-8"
        )
        settings = RagSettings()
        stats = build_index([tmp_path], settings=settings)
        assert stats.added >= 1

        results = search("apples", settings=settings)
        assert len(results) > 0
        assert results[0].source
        assert isinstance(results[0].text, str)

    def test_incremental_only_re_embeds_changed(
        self, tmp_path: Path, rag_env, fake_rag_backend
    ) -> None:
        from agent_lg.rag import RagSettings, build_index

        (tmp_path / "a.md").write_text("# A\n\nbody A", encoding="utf-8")
        (tmp_path / "b.md").write_text("# B\n\nbody B", encoding="utf-8")

        settings = RagSettings()
        first = build_index([tmp_path], settings=settings)
        assert first.added >= 2

        # 改 a.md
        (tmp_path / "a.md").write_text("# A\n\nbody A modified", encoding="utf-8")
        second = build_index([tmp_path], settings=settings)

        # b.md 没动 → 至少 1 unchanged;a.md 至少 1 加 + 1 删
        assert second.unchanged >= 1
        assert second.added >= 1
        assert second.deleted >= 1

    def test_rebuild_clears_old_data(
        self, tmp_path: Path, rag_env, fake_rag_backend
    ) -> None:
        from agent_lg.rag import RagSettings, build_index

        (tmp_path / "a.md").write_text("# A\n\nbody A", encoding="utf-8")
        settings = RagSettings()
        build_index([tmp_path], settings=settings)

        # 删 a.md 后 --rebuild,库应只剩 b.md 内容
        (tmp_path / "a.md").unlink()
        (tmp_path / "b.md").write_text("# B\n\nbody B", encoding="utf-8")
        stats = build_index([tmp_path], settings=settings, rebuild=True)

        # rebuild 把库清空再 add → unchanged=0, deleted=0, 全部走 add
        assert stats.unchanged == 0
        assert stats.deleted == 0
        assert stats.added >= 1


@pytest.fixture
def fake_rag_backend_qdrant(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """同 fake_rag_backend,但 store 用真 QdrantStore(嵌入式)。"""
    from agent_lg.rag import indexer as indexer_mod
    from agent_lg.rag import service as service_mod
    from agent_lg.rag.store import QdrantStore

    fake = FakeEmbeddings(dim=64)

    class FakeEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return fake.embed_query(text)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return fake.embed_documents(texts)

    def _build_store(settings, *, fresh: bool = False):
        return QdrantStore(settings, fresh=fresh)

    def _build_embedder(settings):
        return FakeEmbedder()

    monkeypatch.setattr(indexer_mod, "build_store", _build_store)
    monkeypatch.setattr(indexer_mod, "build_embedder", _build_embedder)
    monkeypatch.setattr(service_mod, "build_store", _build_store)
    monkeypatch.setattr(service_mod, "build_embedder", _build_embedder)
    return _build_embedder


@pytest.fixture
def rag_env_qdrant(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_STORE_BACKEND", "qdrant")
    monkeypatch.setenv("RAG_QDRANT_PATH", str(tmp_path / ".qdrant"))
    monkeypatch.setenv("RAG_EMBEDDING_DIM", "64")  # 对齐 FakeEmbeddings dim
    monkeypatch.chdir(tmp_path)


class TestBuildAndSearchQdrant:
    def test_full_build_then_search_returns_hits(
        self, tmp_path: Path, rag_env_qdrant, fake_rag_backend_qdrant
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.rag.search import search

        (tmp_path / "a.md").write_text(
            "# Alpha\n\nAlpha document about apples.", encoding="utf-8"
        )
        settings = RagSettings()
        stats = build_index([tmp_path], settings=settings)
        assert stats.added >= 1

        results = search("apples", settings=settings)
        # 只断「有命中 + 字段正确」,不断 score 绝对值(FakeEmbeddings 不归一化)
        assert len(results) > 0
        assert results[0].source
        assert isinstance(results[0].text, str)

    def test_incremental_only_re_embeds_changed(
        self, tmp_path: Path, rag_env_qdrant, fake_rag_backend_qdrant
    ) -> None:
        from agent_lg.rag import RagSettings, build_index

        (tmp_path / "a.md").write_text("# A\n\nbody A", encoding="utf-8")
        (tmp_path / "b.md").write_text("# B\n\nbody B", encoding="utf-8")
        settings = RagSettings()
        first = build_index([tmp_path], settings=settings)
        assert first.added >= 2

        (tmp_path / "a.md").write_text("# A\n\nbody A modified", encoding="utf-8")
        second = build_index([tmp_path], settings=settings)
        # b.md 没动 → 至少 1 unchanged(验证 existing_ids diff 在 Qdrant 上工作)
        assert second.unchanged >= 1
        assert second.added >= 1
        assert second.deleted >= 1


# ---------------------------------------------------------------------------
# Chroma hybrid 端到端
# ---------------------------------------------------------------------------

# jieba 缺失时走 xfail(strict=True),不许静默 skip(三条红线)。
# 本环境已装 jieba,应正常 pass。
_jieba_missing = importlib.util.find_spec("jieba") is None


@pytest.mark.xfail(
    _jieba_missing,
    strict=True,
    reason="需 jieba:运行 `uv add jieba` 安装后重跑",
)
class TestChromaHybrid:
    """hybrid 开:术语型 query 命中纯 dense 可能漏的 chunk。真 build+search。

    dense 侧 embedder 用 FakeEmbeddings(sha256 固定向量)——术语型 query 与
    目标 chunk 的 dense 相似度取决于 hash 巧合,无法保证排前。
    sparse 腿(真 rank_bm25 + jieba 分词)对术语精确匹配打高分,补回目标 chunk。
    断言:hybrid on 时 search 结果包含术语精确匹配的 chunk。
    """

    def test_chroma_hybrid_recovers_term_match(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """hybrid 开:术语型 query 在 sparse 腿补回,命中目标 chunk。"""
        # --- env ---
        bm25_dir = tmp_path / ".bm25"
        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
        monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
        monkeypatch.setenv("RAG_HYBRID_ENABLED", "true")
        monkeypatch.setenv("RAG_BM25_PATH", str(bm25_dir))
        monkeypatch.chdir(tmp_path)

        from agent_lg.rag import RagSettings, build_index
        from agent_lg.rag import indexer as indexer_mod
        from agent_lg.rag import service as service_mod
        from agent_lg.rag.search import search
        from agent_lg.rag.sparse.bm25_store import ChromaSparseRetriever
        from agent_lg.rag.sparse.analyzer import JiebaAnalyzer
        from agent_lg.rag.store import ChromaStore

        settings = RagSettings()

        # --- fake embedder(定长向量,dense 对术语 query 无强偏好) ---
        fake = FakeEmbeddings(dim=64)

        class FakeEmbedder:
            def embed_query(self, text: str) -> list[float]:
                return fake.embed_query(text)

            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return fake.embed_documents(texts)

        # --- 真实 sparse retriever(真 rank_bm25 + jieba) ---
        real_sparse = ChromaSparseRetriever(settings, analyzer=JiebaAnalyzer())

        def _build_store(s, *, fresh: bool = False):
            return ChromaStore(s, fresh=fresh)

        def _build_embedder(s):
            return FakeEmbedder()

        def _build_sparse(s, *, analyzer=None):
            return real_sparse

        # patch indexer 模块(build 侧)
        monkeypatch.setattr(indexer_mod, "build_store", _build_store)
        monkeypatch.setattr(indexer_mod, "build_embedder", _build_embedder)
        monkeypatch.setattr(indexer_mod, "build_sparse_retriever", _build_sparse)
        # patch service 模块(search/retriever 侧)
        monkeypatch.setattr(service_mod, "build_store", _build_store)
        monkeypatch.setattr(service_mod, "build_embedder", _build_embedder)
        monkeypatch.setattr(service_mod, "build_sparse_retriever", _build_sparse)

        # --- 构造语料:一个术语高密 chunk,几个干扰 chunk ---
        src = tmp_path / "docs"
        src.mkdir()
        # 目标 chunk:含稀有术语 "量子纠错码"
        (src / "target.md").write_text(
            "# 量子计算\n\n量子纠错码是容错量子计算的核心技术。", encoding="utf-8"
        )
        # 干扰 chunk:无该术语
        (src / "noise1.md").write_text(
            "# 机器学习\n\n深度学习在图像识别领域取得了重大突破。", encoding="utf-8"
        )
        (src / "noise2.md").write_text(
            "# 数据库\n\n关系型数据库使用 SQL 进行查询操作。", encoding="utf-8"
        )

        # --- build(hybrid on:full pipeline) ---
        stats = build_index([src], settings=settings)
        assert stats.added >= 1

        # --- search ---
        results = search("量子纠错码", settings=settings, top_k=5)

        # --- 断言:hybrid on 时术语匹配 chunk 在结果中 ---
        texts = [r.text for r in results]
        assert any(
            "量子纠错码" in t for t in texts
        ), f"hybrid on 时术语 query 应命中目标 chunk,实际结果: {texts}"
