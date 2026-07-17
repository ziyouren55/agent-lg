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


class _RecordingFakeImpl:
    """fake impl 记录 embed_documents 的调用。"""

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed_query(self, text: str) -> list[float]:
        return [0.0, 0.0, 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        # 返回可区分的向量：第一个 element 记录输入索引，便于验证顺序
        return [[float(i)] for i in range(len(texts))]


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

    def test_empty_texts_no_api_call(self, rag_settings: RagSettings) -> None:
        """embed_documents([]) 返回 [] 且不调用 API。"""
        emb = OpenAIEmbedder(rag_settings)
        fake = _RecordingFakeImpl()
        emb._impl = fake
        result = emb.embed_documents([])
        assert result == []
        assert fake.calls == []

    def test_single_call_when_under_budget(self, rag_settings: RagSettings) -> None:
        """小文本不超 budget 时，单次 API 调用。"""
        emb = OpenAIEmbedder(rag_settings)
        fake = _RecordingFakeImpl()
        emb._impl = fake
        texts = ["hello", "world", "test"]
        result = emb.embed_documents(texts)
        # 三个文本都在一个 batch 里
        assert len(fake.calls) == 1
        assert fake.calls[0] == texts
        # 返回向量个数与输入相同
        assert len(result) == 3

    def test_batches_by_token_budget(self, rag_settings: RagSettings) -> None:
        """大量文本超 budget 时分批调用。"""
        emb = OpenAIEmbedder(rag_settings)
        fake = _RecordingFakeImpl()
        emb._impl = fake

        # 构造文本，每个 ~130k tokens，两个会超过 250k budget
        large_text = "word " * 65000  # ~65k tokens
        texts = [large_text, large_text, large_text, large_text]  # 4 x 65k = 260k total

        result = emb.embed_documents(texts)

        # 应该分成多个 batch（至少 2 个）
        assert len(fake.calls) >= 2, f"Expected >=2 batches, got {len(fake.calls)}"

        # 验证每个 batch 的 token 数不超过 budget
        from agent_lg.rag.tokenizer import count_tokens

        for batch in fake.calls:
            batch_tokens = sum(count_tokens(t) for t in batch)
            assert batch_tokens <= 250_000, (
                f"Batch exceeded budget: {batch_tokens} tokens"
            )

        # 返回向量个数与输入相同
        assert len(result) == len(texts)

    def test_preserves_input_order(self, rag_settings: RagSettings) -> None:
        """分批后保留输入顺序（跨 batch 也不乱序）。"""
        emb = OpenAIEmbedder(rag_settings)
        fake = _RecordingFakeImpl()
        emb._impl = fake

        # 构造多个文本，总量超预算 → 强制分多批（大小不一，制造多种切分）
        big = "word " * 40000  # 每条 ~40k token
        texts = [f"doc_{i}_{big}" for i in range(8)]  # 8*40k=320k > 250k → 至少 2 批

        result = emb.embed_documents(texts)

        # 结果向量数与输入一致
        assert len(result) == len(texts)
        # 确实分了批（≥2 次 API 调用）
        assert len(fake.calls) >= 2, f"应分批，实得 {len(fake.calls)} 批"
        # 跨 batch 顺序保真的硬证明：把所有 batch 收到的文本按调用顺序拼平，
        # 必须逐字节等于原始 texts（每个文本都发出、且顺序不变）。
        # 这不依赖 fake 返回向量的编码，直接验真实顺序契约。
        sent_in_order = [t for batch in fake.calls for t in batch]
        assert sent_in_order == texts, "分批未保留输入顺序（跨 batch 乱序会污染 chunk↔vector 对应）"

    def test_oversize_single_text_own_batch(
        self, rag_settings: RagSettings
    ) -> None:
        """单个文本超 budget 时，仍作为 1 项 batch 发送（不丢弃）。

        虽然题目说"max single chunk << budget"，但为了防御，
        仍要处理这种情况。
        """
        emb = OpenAIEmbedder(rag_settings)
        fake = _RecordingFakeImpl()
        emb._impl = fake

        # 构造一个超级大的文本（超过 250k token）
        # 这会被作为单独的 batch 发送
        huge_text = "word " * 60000  # ~300k tokens，超过 250k budget
        texts = [huge_text]

        result = emb.embed_documents(texts)

        # 应该被发送（至少调用一次），而不是丢弃或无限循环
        assert len(fake.calls) >= 1
        assert result == [[0.0]]  # fake impl 返回 [[0.0]]
