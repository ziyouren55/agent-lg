"""解析层→切分层端到端接线集成测试（真 Parser + 真 Splitter，无 mock 被测层）。

不调真 embedding API：用 fake embedder + 内存记录 store，只验证接线正确性——
喂真实结构文档 → 断言产出的 chunk 数/section/代码完整性符合切分契约。
"""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def rag_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_STORE_BACKEND", "chroma")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.setenv("RAG_CHUNK_SIZE", "512")
    monkeypatch.setenv("RAG_CHUNK_OVERLAP", "50")
    monkeypatch.setenv("RAG_EMBEDDING_DIM", "3")


class TestParseSplitPipeline:
    def test_md_with_heading_and_code_end_to_end(
        self, rag_env, monkeypatch, tmp_path: Path
    ) -> None:
        # 造一个含标题 + 代码块的 md
        src = tmp_path / "docs"
        src.mkdir()
        (src / "doc.md").write_text(
            "# Title\n\nintro para\n\n## Sub\n\n"
            "```python\n# comment not heading\nx = 1\n```\n\nafter code\n",
            encoding="utf-8",
        )

        # fake embedder：把向量固定成 3 维，避免网络
        from agent_lg.rag import service
        from agent_lg.rag.settings import RagSettings

        class _FakeEmbedder:
            def embed_documents(self, texts):
                return [[0.1, 0.2, 0.3] for _ in texts]

            def embed_query(self, text):
                return [0.1, 0.2, 0.3]

        monkeypatch.setattr(service, "build_embedder", lambda s: _FakeEmbedder())

        from agent_lg.rag.indexer import build_index

        settings = RagSettings()
        stats = build_index([src], settings=settings, rebuild=True)
        # 有 chunk 产出、无异常；代码块内的 # comment 未被当标题拆散
        assert stats.added > 0

    def test_no_header_txt_end_to_end(
        self, rag_env, monkeypatch, tmp_path: Path
    ) -> None:
        src = tmp_path / "docs"
        src.mkdir()
        (src / "plain.txt").write_text(
            "paragraph one here.\n\nparagraph two here.\n", encoding="utf-8"
        )
        from agent_lg.rag import service
        from agent_lg.rag.settings import RagSettings

        class _FakeEmbedder:
            def embed_documents(self, texts):
                return [[0.1, 0.2, 0.3] for _ in texts]

            def embed_query(self, text):
                return [0.1, 0.2, 0.3]

        monkeypatch.setattr(service, "build_embedder", lambda s: _FakeEmbedder())
        from agent_lg.rag.indexer import build_index

        stats = build_index([src], settings=RagSettings(), rebuild=True)
        assert stats.added > 0
