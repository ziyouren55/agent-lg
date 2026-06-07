"""真 Chroma + fake embedding 端到端验 build + similarity_search。

不调真实 embedding API:用 hash → 固定向量的 fake embedding。
LangChain 的 Embeddings 接口要求 embed_documents / embed_query。
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import Any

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
def fake_open_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """patch open_store:仍用真 Chroma,但 embedding 走 FakeEmbeddings。"""
    from langchain_chroma import Chroma

    def _open(settings: Any, *, fresh: bool = False) -> Chroma:
        import shutil

        import chromadb

        if fresh and settings.chroma_path.exists():
            # 释放 rust bindings 全局连接池,再删目录——否则新建同路径库会拿到只读连接
            chromadb.api.client.Client.clear_system_cache()
            shutil.rmtree(settings.chroma_path)
        settings.chroma_path.mkdir(parents=True, exist_ok=True)
        return Chroma(
            collection_name="docs",
            embedding_function=FakeEmbeddings(),
            persist_directory=str(settings.chroma_path),
        )

    from agent_lg.rag import indexer as indexer_mod

    monkeypatch.setattr(indexer_mod, "open_store", _open)
    return _open


@pytest.fixture
def rag_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)


class TestBuildAndSearch:
    def test_full_build_then_search_returns_hits(
        self, tmp_path: Path, rag_env, fake_open_store
    ) -> None:
        from agent_lg.rag import RagSettings, build_index

        (tmp_path / "a.md").write_text(
            "# Alpha\n\nAlpha document about apples.", encoding="utf-8"
        )
        (tmp_path / "b.md").write_text(
            "# Beta\n\nBeta document about bananas.", encoding="utf-8"
        )
        (tmp_path / "c.md").write_text(
            "# Gamma\n\nGamma document about cherries.", encoding="utf-8"
        )

        settings = RagSettings()
        stats = build_index([tmp_path], settings=settings)
        assert stats.added >= 3

        # 用相同的 fake_open_store 打开库做 search
        store = fake_open_store(settings, fresh=False)
        results = store.similarity_search("apples", k=3)
        assert len(results) > 0
        # 结果带 source / section / text metadata
        meta = results[0].metadata
        assert "source" in meta
        assert "section" in meta
        assert "text" in meta

    def test_incremental_only_re_embeds_changed(
        self, tmp_path: Path, rag_env, fake_open_store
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
        self, tmp_path: Path, rag_env, fake_open_store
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
