"""元数据过滤端到端集成测——真 Parser+Split+indexer+带 filter search，mock embedding 边界。"""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def rag_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_STORE_BACKEND", "chroma")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.setenv("RAG_EMBEDDING_DIM", "3")


class _FakeEmbedder:
    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text):
        return [0.1, 0.2, 0.3]


@pytest.fixture
def fake_embedder_patched(monkeypatch: pytest.MonkeyPatch):
    """Patch build_embedder at both service and indexer import points."""
    fake = _FakeEmbedder()
    from agent_lg.rag import indexer, service

    # Patch at service (for search and indexer to use)
    monkeypatch.setattr(service, "build_embedder", lambda s: fake)
    # Also patch at indexer (since it imports the name directly)
    monkeypatch.setattr(indexer, "build_embedder", lambda s: fake)
    return fake


class TestFilterPipeline:
    def test_source_prefix_end_to_end(
        self, rag_env, fake_embedder_patched, tmp_path: Path
    ) -> None:
        """test_source_prefix_end_to_end: 不同目录的文档通过 source_prefix 过滤。"""
        src = tmp_path / "docs"
        (src / "specs").mkdir(parents=True)
        (src / "plans").mkdir(parents=True)
        (src / "specs" / "a.md").write_text("# 设计\n\nspec 内容一段。\n", encoding="utf-8")
        (src / "plans" / "b.md").write_text("# 计划\n\nplan 内容一段。\n", encoding="utf-8")

        from agent_lg.rag.settings import RagSettings
        from agent_lg.rag import indexer

        settings = RagSettings()
        indexer.build_index([src], settings=settings, rebuild=True)

        from agent_lg.rag.search import search
        from agent_lg.rag.store import MetadataFilter

        hits = search("内容", settings=settings, where=MetadataFilter(source_prefix="specs"))
        assert len(hits) >= 1
        assert all(h.source.startswith("specs/") for h in hits)

        all_hits = search("内容", settings=settings)
        assert any(h.source.startswith("plans/") for h in all_hits)

    def test_section_prefix_with_mixed_corpus(
        self, rag_env, fake_embedder_patched, tmp_path: Path
    ) -> None:
        """test_section_prefix_with_mixed_corpus: 混合语料库（有标题 md + 无标题 txt）

        验证 section_prefix 过滤在混合语料库下的行为：
        1. 无标题文本（无 section 字段）不应该崩溃
        2. 只返回有相符合标题的块
        3. 无标题的块被正确排除（虽然它没有 section_prefixes 字段）
        """
        src = tmp_path / "docs"
        src.mkdir(parents=True)

        # 创建有标题的 markdown 文档
        (src / "design.md").write_text(
            "# 设计\n\n这是设计文档的内容。\n\n## 设计原则\n\n设计要点在此。\n",
            encoding="utf-8"
        )
        (src / "implementation.md").write_text(
            "# 实现\n\n这是实现文档的内容。\n",
            encoding="utf-8"
        )

        # 创建无标题的纯文本文件（no-heading .txt）
        (src / "notes.txt").write_text(
            "这是一些没有标题的杂记和笔记。\n内容在此。\n",
            encoding="utf-8"
        )

        from agent_lg.rag.settings import RagSettings
        from agent_lg.rag import indexer

        settings = RagSettings()
        indexer.build_index([src], settings=settings, rebuild=True)

        from agent_lg.rag.search import search
        from agent_lg.rag.store import MetadataFilter

        # 关键测试：section_prefix 过滤在混合语料库下不应该崩溃
        hits = search("内容", settings=settings, where=MetadataFilter(section_prefix="设计"))

        # 验证：只返回 section 以"设计"开头的块
        assert len(hits) >= 1, "应该找到至少一个设计相关的块"

        # 所有命中的块都应该有"设计"标题
        for h in hits:
            assert h.section.startswith("设计"), f"预期 section='设计*'，得到 '{h.section}'"

        # 验证：无标题的 notes.txt 块被正确排除
        # notes.txt 由于没有标题，会产生空 section="" 的块，这类块没有 section_prefixes 字段
        # 过滤应该将其排除（missing key 不匹配任何条件）
        for h in hits:
            assert not h.source.endswith("notes.txt"), \
                f"无标题文本块不应该被返回，但命中了 {h.source}"

        # 侧面验证：无过滤时，notes.txt 的块应该存在（虽然被排除了）
        all_hits = search("内容", settings=settings)
        assert any(h.source.endswith("notes.txt") for h in all_hits), \
            "无过滤的全量搜索中应该包含 notes.txt 的块"


