"""QdrantStore where 下推单测——真 Qdrant 嵌入式临时库，fake 向量。"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.rag.metadata import path_prefixes, section_prefixes


@pytest.fixture
def qdrant_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_STORE_BACKEND", "qdrant")
    monkeypatch.setenv("RAG_QDRANT_PATH", str(tmp_path / ".qdrant"))
    monkeypatch.setenv("RAG_EMBEDDING_DIM", "3")
    from agent_lg.rag.settings import RagSettings

    return RagSettings()


def _meta(source: str, section: str, text: str) -> dict:
    return {
        "source": source,
        "section": section,
        "text": text,
        "source_prefixes": path_prefixes(source),
        "section_prefixes": section_prefixes(section),
    }


class TestQdrantFilter:
    def test_source_prefix_filters(self, qdrant_settings) -> None:
        from agent_lg.rag.store import MetadataFilter, QdrantStore

        store = QdrantStore(qdrant_settings, fresh=True)
        store.add(
            ids=["0000000000000001", "0000000000000002"],
            vectors=[[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]],
            metadatas=[_meta("specs/x.md", "设计", "alpha"), _meta("plans/y.md", "计划", "beta")],
        )
        hits = store.query([1.0, 0.0, 0.0], k=5, where=MetadataFilter(source_prefix="specs"))
        assert {h.metadata["source"] for h in hits} == {"specs/x.md"}

    def test_section_prefix_filters(self, qdrant_settings) -> None:
        from agent_lg.rag.store import MetadataFilter, QdrantStore

        store = QdrantStore(qdrant_settings, fresh=True)
        store.add(
            ids=["0000000000000001", "0000000000000002"],
            vectors=[[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]],
            metadatas=[_meta("d1.md", "设计 > 背景", "alpha"), _meta("d2.md", "计划 > 排期", "beta")],
        )
        hits = store.query([1.0, 0.0, 0.0], k=5, where=MetadataFilter(section_prefix="设计"))
        assert {h.metadata["source"] for h in hits} == {"d1.md"}

    def test_no_filter_returns_all(self, qdrant_settings) -> None:
        from agent_lg.rag.store import MetadataFilter, QdrantStore

        store = QdrantStore(qdrant_settings, fresh=True)
        store.add(
            ids=["0000000000000001", "0000000000000002"],
            vectors=[[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]],
            metadatas=[_meta("specs/x.md", "", "alpha"), _meta("plans/y.md", "", "beta")],
        )
        assert len(store.query([1.0, 0.0, 0.0], k=5)) == 2
        assert len(store.query([1.0, 0.0, 0.0], k=5, where=MetadataFilter())) == 2

    def test_no_recall_loss_low_ranked_match(self, qdrant_settings) -> None:
        from agent_lg.rag.store import MetadataFilter, QdrantStore

        store = QdrantStore(qdrant_settings, fresh=True)
        store.add(
            ids=["0000000000000001", "0000000000000002", "0000000000000003", "0000000000000004"],
            vectors=[[1.0, 0.0, 0.0], [0.99, 0.01, 0.0], [0.98, 0.02, 0.0], [0.0, 0.0, 1.0]],
            metadatas=[
                _meta("plans/a.md", "", "pa"),
                _meta("plans/b.md", "", "pb"),
                _meta("plans/c.md", "", "pc"),
                _meta("specs/z.md", "", "sz"),
            ],
        )
        hits = store.query([1.0, 0.0, 0.0], k=1, where=MetadataFilter(source_prefix="specs"))
        assert {h.metadata["source"] for h in hits} == {"specs/z.md"}
