"""embedding 层单测——OpenAIEmbedder 满足 Embedder 协议,委托给内部 impl。

不调真 embedding API:替换 OpenAIEmbedder 内部持有的 impl 为 fake。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.rag.embedding import Embedder, OpenAIEmbedder
from agent_lg.rag.settings import RagSettings


@pytest.fixture
def rag_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> RagSettings:
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
    monkeypatch.chdir(tmp_path)
    return RagSettings()


class _FakeImpl:
    """替身 OpenAIEmbeddings:embed_query/embed_documents 返回定长零向量。"""

    def embed_query(self, text: str) -> list[float]:
        return [0.0, 0.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0, 0.0, 0.0] for _ in texts]


class TestOpenAIEmbedder:
    def test_satisfies_embedder_protocol(self, rag_settings: RagSettings) -> None:
        emb = OpenAIEmbedder(rag_settings)
        assert isinstance(emb, Embedder)  # runtime_checkable 结构化子类型

    def test_embed_query_delegates_to_impl(
        self, rag_settings: RagSettings
    ) -> None:
        emb = OpenAIEmbedder(rag_settings)
        emb._impl = _FakeImpl()  # 替换内部 impl,不调真 API
        assert emb.embed_query("hi") == [0.0, 0.0, 0.0]

    def test_embed_documents_delegates_to_impl(
        self, rag_settings: RagSettings
    ) -> None:
        emb = OpenAIEmbedder(rag_settings)
        emb._impl = _FakeImpl()
        assert emb.embed_documents(["a", "b"]) == [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
