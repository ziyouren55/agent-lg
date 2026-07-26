"""indexer 单测——重点验 chunk_id 三元组哈希 + 增量 diff 集合。

用 FakeStore 替代真 Chroma,只验 indexer 的 diff 计算逻辑。
真实 Chroma + embedding 走 tests/integration/rag/。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent_lg.rag.indexer import _chunk_id, build_index
from agent_lg.rag.settings import RagSettings


@pytest.fixture
def rag_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RagSettings:
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)
    return RagSettings()


class FakeStore:
    """模拟新 VectorStore 接口:add(ids,vectors,metadatas)/delete/existing_ids。"""

    def __init__(self) -> None:
        self.data: dict[str, dict[str, Any]] = {}

    def add(
        self,
        ids: list[str],
        vectors: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        for i, v, m in zip(ids, vectors, metadatas, strict=True):
            # 存 metadata.text 作为"embedding 输入文本"的可观测记录:
            # indexer 显式 embed 的文本 = _embed_text(chunk) → 存进 vectors 不好断言,
            # 改成让 FakeEmbedder 记录被 embed 的文本(见下方 fake_embedder)。
            self.data[i] = {"vector": v, "metadata": m}

    def delete(self, ids: list[str]) -> None:
        for i in ids:
            self.data.pop(i, None)

    def existing_ids(self) -> set[str]:
        return set(self.data.keys())


class FakeEmbedder:
    """记录被 embed 的文本(供 TestEmbedTextSwitch 断言 embedding 输入)。"""

    def __init__(self) -> None:
        self.embedded_docs: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        return [0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded_docs.extend(texts)
        return [[0.0] for _ in texts]


@pytest.fixture
def fake_store(monkeypatch: pytest.MonkeyPatch) -> FakeStore:
    """patch build_store 返回 FakeStore,build_embedder 返回 FakeEmbedder。"""
    store = FakeStore()
    embedder = FakeEmbedder()
    from agent_lg.rag import indexer as indexer_mod

    monkeypatch.setattr(
        indexer_mod, "build_store", lambda settings, *, fresh: store
    )
    monkeypatch.setattr(indexer_mod, "build_embedder", lambda settings: embedder)
    store.embedder = embedder  # 挂上,方便测试取 embedded_docs
    return store


class TestChunkId:
    def test_different_source_yields_different_id(self) -> None:
        a = _chunk_id("a.md", "S", "body")
        b = _chunk_id("b.md", "S", "body")
        assert a != b

    def test_different_section_yields_different_id(self) -> None:
        a = _chunk_id("x.md", "S1", "body")
        b = _chunk_id("x.md", "S2", "body")
        assert a != b

    def test_different_text_yields_different_id(self) -> None:
        a = _chunk_id("x.md", "S", "body1")
        b = _chunk_id("x.md", "S", "body2")
        assert a != b

    def test_same_triple_yields_same_id(self) -> None:
        assert _chunk_id("x.md", "S", "b") == _chunk_id("x.md", "S", "b")

    def test_id_is_16_chars_hex(self) -> None:
        i = _chunk_id("a", "b", "c")
        assert len(i) == 16
        assert all(c in "0123456789abcdef" for c in i)


class TestBuildIndexDiff:
    def test_first_build_all_added(
        self, tmp_path: Path, rag_settings: RagSettings, fake_store: FakeStore
    ) -> None:
        (tmp_path / "a.md").write_text("# A\n\nbody A", encoding="utf-8")
        (tmp_path / "b.md").write_text("# B\n\nbody B", encoding="utf-8")

        stats = build_index([tmp_path], settings=rag_settings)

        assert stats.added >= 2
        assert stats.deleted == 0
        assert stats.unchanged == 0

    def test_unchanged_files_not_re_added(
        self, tmp_path: Path, rag_settings: RagSettings, fake_store: FakeStore
    ) -> None:
        (tmp_path / "a.md").write_text("# A\n\nbody A", encoding="utf-8")
        build_index([tmp_path], settings=rag_settings)

        stats = build_index([tmp_path], settings=rag_settings)
        assert stats.added == 0
        assert stats.deleted == 0
        assert stats.unchanged >= 1

    def test_modified_file_re_indexes_only_changed_chunks(
        self, tmp_path: Path, rag_settings: RagSettings, fake_store: FakeStore
    ) -> None:
        (tmp_path / "a.md").write_text("# A\n\nbody A", encoding="utf-8")
        (tmp_path / "b.md").write_text("# B\n\nbody B", encoding="utf-8")
        build_index([tmp_path], settings=rag_settings)

        # 只改 a.md
        (tmp_path / "a.md").write_text("# A\n\nbody A modified", encoding="utf-8")
        stats = build_index([tmp_path], settings=rag_settings)

        # a.md 的旧 chunk 被删,新 chunk 加;b.md 不动
        assert stats.added >= 1
        assert stats.deleted >= 1
        assert stats.unchanged >= 1  # b.md 至少 1 个 chunk 没变

    def test_deleted_file_removes_chunks(
        self, tmp_path: Path, rag_settings: RagSettings, fake_store: FakeStore
    ) -> None:
        (tmp_path / "a.md").write_text("# A\n\nbody A", encoding="utf-8")
        (tmp_path / "b.md").write_text("# B\n\nbody B", encoding="utf-8")
        build_index([tmp_path], settings=rag_settings)

        (tmp_path / "a.md").unlink()
        stats = build_index([tmp_path], settings=rag_settings)

        assert stats.added == 0
        assert stats.deleted >= 1

    def test_unreadable_file_does_not_abort_build(
        self,
        tmp_path: Path,
        rag_settings: RagSettings,
        fake_store: FakeStore,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import logging

        (tmp_path / "good.md").write_text("# G\n\nbody", encoding="utf-8")
        # 写一个二进制文件(非 utf-8)伪装成 .md
        (tmp_path / "bad.md").write_bytes(b"\xff\xfe\x00\x00\xff invalid utf-8")

        with caplog.at_level(logging.WARNING, logger="agent_lg.rag.indexer"):
            stats = build_index([tmp_path], settings=rag_settings)

        # good.md 仍被索引
        assert stats.added >= 1
        # 跳过 bad.md 时记 warning
        assert any("bad.md" in rec.message for rec in caplog.records)


class TestHybridSparse:
    def test_build_index_feeds_sparse_when_hybrid(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """hybrid 开时,build_index 把全量 chunk 喂 sparse.index。"""
        from agent_lg.rag import indexer as idx_mod

        fed: dict[str, list[str]] = {}

        class _FakeSparse:
            def index(
                self,
                ids: list[str],
                texts: list[str],
                metadatas: list[dict[str, object]],
            ) -> None:
                fed["ids"] = list(ids)
                fed["texts"] = list(texts)

        # fake store + embedder (与其他 TestBuildIndexDiff 测试同范式)
        store = FakeStore()
        embedder = FakeEmbedder()
        monkeypatch.setattr(idx_mod, "build_store", lambda settings, *, fresh: store)
        monkeypatch.setattr(idx_mod, "build_embedder", lambda settings: embedder)
        monkeypatch.setattr(idx_mod, "build_sparse_retriever", lambda s: _FakeSparse())

        # 造一个 md 文件
        src = tmp_path / "docs"
        src.mkdir()
        (src / "a.md").write_text("# Title\n\ncancel token content", encoding="utf-8")

        from agent_lg.rag.settings import RagSettings

        s = RagSettings(
            embedding_base_url="http://x",
            embedding_api_key="k",
            hybrid_enabled=True,
            chroma_path=tmp_path / "chroma",
        )
        idx_mod.build_index([src], settings=s)

        assert fed.get("ids"), "sparse.index 未被调用或 ids 为空"
        assert any(
            "cancel token" in t for t in fed.get("texts", [])
        ), "sparse.index 未收到预期文本"

    def test_build_index_skips_sparse_when_hybrid_off(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """hybrid 关时,build_index 不调用 sparse.index。"""
        from agent_lg.rag import indexer as idx_mod

        sparse_called = {"called": False}

        class _FakeSparse:
            def index(self, ids, texts, metadatas) -> None:  # type: ignore[override]
                sparse_called["called"] = True

        store = FakeStore()
        embedder = FakeEmbedder()
        monkeypatch.setattr(idx_mod, "build_store", lambda settings, *, fresh: store)
        monkeypatch.setattr(idx_mod, "build_embedder", lambda settings: embedder)
        # hybrid 关时 build_sparse_retriever 返回 None
        monkeypatch.setattr(idx_mod, "build_sparse_retriever", lambda s: None)

        src = tmp_path / "docs"
        src.mkdir()
        (src / "a.md").write_text("# Title\n\nbody", encoding="utf-8")

        from agent_lg.rag.settings import RagSettings

        s = RagSettings(
            embedding_base_url="http://x",
            embedding_api_key="k",
            hybrid_enabled=False,
            chroma_path=tmp_path / "chroma",
        )
        idx_mod.build_index([src], settings=s)

        assert not sparse_called["called"], "hybrid 关时不应调用 sparse.index"


class TestEmbedTextSwitch:
    def test_default_does_not_prepend_section(
        self, tmp_path: Path, rag_settings: RagSettings, fake_store: FakeStore
    ) -> None:
        (tmp_path / "a.md").write_text("# Title\n\nthe body line", encoding="utf-8")
        build_index([tmp_path], settings=rag_settings)

        embedded = fake_store.embedder.embedded_docs
        assert any("the body line" in t for t in embedded)
        assert not any(t.startswith("Title\n\n") for t in embedded)

    def test_embed_with_section_prepends(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fake_store: FakeStore,
    ) -> None:
        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
        monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
        monkeypatch.setenv("RAG_EMBED_WITH_SECTION", "true")
        monkeypatch.chdir(tmp_path)
        from agent_lg.rag.settings import RagSettings as RS

        s = RS()
        (tmp_path / "a.md").write_text("# Title\n\nthe body", encoding="utf-8")
        build_index([tmp_path], settings=s)

        embedded = fake_store.embedder.embedded_docs
        assert any(t.startswith("Title\n\n") for t in embedded)
        # metadata.text 里仍是原文(不含 section 前缀)
        meta_texts = [d["metadata"]["text"] for d in fake_store.data.values()]
        assert any(t == "the body" for t in meta_texts)
