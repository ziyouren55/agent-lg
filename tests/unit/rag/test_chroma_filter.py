"""ChromaStore where 下推单测——真 Chroma 临时库，fake 向量。

不 mock ChromaStore（被测层就是它）；embedding 不参与（直塞向量）。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.rag.metadata import path_prefixes, section_prefixes


@pytest.fixture
def chroma_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)
    from agent_lg.rag.settings import RagSettings

    return RagSettings()


def _meta(source: str, section: str, text: str) -> dict:
    meta = {
        "source": source,
        "section": section,
        "text": text,
    }
    # Chroma doesn't allow empty list metadata, so only add if non-empty
    prefixes = path_prefixes(source)
    if prefixes:
        meta["source_prefixes"] = prefixes
    prefixes = section_prefixes(section)
    if prefixes:
        meta["section_prefixes"] = prefixes
    return meta


class TestChromaFilter:
    def test_source_prefix_filters(self, chroma_settings) -> None:
        from agent_lg.rag.store import ChromaStore, MetadataFilter

        store = ChromaStore(chroma_settings, fresh=True)
        store.add(
            ids=["a", "b"],
            vectors=[[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]],
            metadatas=[
                _meta("specs/x.md", "设计", "alpha"),
                _meta("plans/y.md", "计划", "beta"),
            ],
        )
        hits = store.query(
            [1.0, 0.0, 0.0], k=5, where=MetadataFilter(source_prefix="specs")
        )
        assert {h.metadata["source"] for h in hits} == {"specs/x.md"}

    def test_section_prefix_filters(self, chroma_settings) -> None:
        from agent_lg.rag.store import ChromaStore, MetadataFilter

        store = ChromaStore(chroma_settings, fresh=True)
        store.add(
            ids=["a", "b"],
            vectors=[[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]],
            metadatas=[
                _meta("d1.md", "设计 > 背景", "alpha"),
                _meta("d2.md", "计划 > 排期", "beta"),
            ],
        )
        hits = store.query(
            [1.0, 0.0, 0.0], k=5, where=MetadataFilter(section_prefix="设计")
        )
        assert {h.metadata["source"] for h in hits} == {"d1.md"}

    def test_no_filter_returns_all(self, chroma_settings) -> None:
        from agent_lg.rag.store import ChromaStore, MetadataFilter

        store = ChromaStore(chroma_settings, fresh=True)
        store.add(
            ids=["a", "b"],
            vectors=[[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]],
            metadatas=[_meta("specs/x.md", "", "alpha"), _meta("plans/y.md", "", "beta")],
        )
        assert len(store.query([1.0, 0.0, 0.0], k=5)) == 2
        assert len(store.query([1.0, 0.0, 0.0], k=5, where=MetadataFilter())) == 2

    def test_no_recall_loss_low_ranked_match(self, chroma_settings) -> None:
        # 下推证明：符合前缀但相似度排名靠后的，带 filter 仍被返回（非应用层后过滤）
        from agent_lg.rag.store import ChromaStore, MetadataFilter

        store = ChromaStore(chroma_settings, fresh=True)
        # 3 个高相似度的 plans + 1 个低相似度的 specs
        store.add(
            ids=["p1", "p2", "p3", "s1"],
            vectors=[[1.0, 0.0, 0.0], [0.99, 0.01, 0.0], [0.98, 0.02, 0.0], [0.0, 0.0, 1.0]],
            metadatas=[
                _meta("plans/a.md", "", "pa"),
                _meta("plans/b.md", "", "pb"),
                _meta("plans/c.md", "", "pc"),
                _meta("specs/z.md", "", "sz"),
            ],
        )
        # k=1，但过滤 specs → 必须返回排名最后的 s1，证明过滤下推在检索时生效
        hits = store.query(
            [1.0, 0.0, 0.0], k=1, where=MetadataFilter(source_prefix="specs")
        )
        assert {h.metadata["source"] for h in hits} == {"specs/z.md"}
