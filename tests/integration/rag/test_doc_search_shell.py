"""doc_search 薄壳集成测——真 search + 真 store → markdown round-trip。

守护消费者格式化契约:[N] source · section + 正文,--- 分隔。不 mock search。
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import pytest


class FakeEmbedder:
    def _one(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode("utf-8")).digest()
        raw = (h * 9)[: 64 * 4]
        return list(struct.unpack("64f", raw))

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]


@pytest.fixture
def rag_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)
    from agent_lg.rag import indexer as indexer_mod
    from agent_lg.rag import service as service_mod

    monkeypatch.setattr(service_mod, "build_embedder", lambda s: FakeEmbedder())
    monkeypatch.setattr(indexer_mod, "build_embedder", lambda s: FakeEmbedder())


class TestDocSearchShell:
    def test_returns_markdown_with_source_and_section(
        self, tmp_path: Path, rag_env
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.tools.doc_search import doc_search

        (tmp_path / "a.md").write_text(
            "# Fruit\n\nApples are red.", encoding="utf-8"
        )
        build_index([tmp_path], settings=RagSettings())

        # @tool 包装的对象:用 .invoke 走工具入口
        out = doc_search.invoke({"query": "apples", "top_k": 3})
        assert isinstance(out, str)
        assert "[1]" in out
        assert "a.md" in out
        assert "Fruit" in out  # section 出现

    def test_no_hits_returns_friendly_message(
        self, tmp_path: Path, rag_env
    ) -> None:
        from agent_lg.rag import RagSettings, build_index
        from agent_lg.tools.doc_search import doc_search

        build_index([tmp_path], settings=RagSettings())  # 空库
        out = doc_search.invoke({"query": "nothing", "top_k": 3})
        assert out == "未找到相关文档。"
