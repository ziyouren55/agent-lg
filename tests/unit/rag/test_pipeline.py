"""Retriever 单测——用 fake embedder + fake store 断链路真跑。

被测契约是 Retriever 本身:query→embed→store.query→RetrievedChunk 的编排。
不 mock Retriever(对齐虚假测试审计红线);fake 掉的是它的两个依赖(embedder/
store),那是允许的边界(embedder=外部 API,store=真 DB,单测里都替身)。
"""

from __future__ import annotations

from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.pipeline import Retriever
from agent_lg.rag.store import Hit, MetadataFilter


class FakeEmbedder:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.seen.append(text)
        return [1.0, 2.0, 3.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 2.0, 3.0] for _ in texts]


class FakeStore:
    def __init__(self, hits: list[Hit]) -> None:
        self._hits = hits
        self.queried_with: tuple[list[float], int, MetadataFilter | None] | None = None

    def add(self, ids, vectors, metadatas) -> None:  # noqa: ANN001
        raise AssertionError("retrieve 不应调 add")

    def query(
        self, vector: list[float], k: int, *, where: MetadataFilter | None = None
    ) -> list[Hit]:
        self.queried_with = (vector, k, where)
        return self._hits

    def delete(self, ids) -> None:  # noqa: ANN001
        raise AssertionError("retrieve 不应调 delete")

    def existing_ids(self) -> set[str]:
        return set()


def _hit(id_: str, source: str, section: str, text: str, score: float) -> Hit:
    return Hit(
        id=id_,
        score=score,
        metadata={"source": source, "section": section, "text": text},
    )


class FakeReranker:
    def rerank(self, query, chunks):
        return list(reversed(chunks))


def test_retriever_applies_reranker() -> None:
    store = FakeStore([
        _hit("a", "a.md", "S", "first", 0.9),
        _hit("b", "b.md", "S", "second", 0.8),
    ])
    r = Retriever(
        embedder=FakeEmbedder(), store=store, top_k=5, reranker=FakeReranker()
    )
    chunks = r.retrieve("q")
    assert [c.text for c in chunks] == ["second", "first"]  # reranker 反转生效


def test_retriever_without_reranker_keeps_order() -> None:
    store = FakeStore([
        _hit("a", "a.md", "S", "first", 0.9),
        _hit("b", "b.md", "S", "second", 0.8),
    ])
    r = Retriever(embedder=FakeEmbedder(), store=store, top_k=5, reranker=None)
    chunks = r.retrieve("q")
    assert [c.text for c in chunks] == ["first", "second"]  # 原序
    def test_retrieve_runs_full_chain(self) -> None:
        emb = FakeEmbedder()
        store = FakeStore([_hit("a", "a.md", "S", "alpha body", 0.1)])
        r = Retriever(embedder=emb, store=store, top_k=5)

        chunks = r.retrieve("what is alpha?")

        # 1) query 被 embed 过
        assert emb.seen == ["what is alpha?"]
        # 2) 向量透传给 store.query,k 用默认 top_k,where 为 None
        assert store.queried_with == ([1.0, 2.0, 3.0], 5, None)
        # 3) Hit → RetrievedChunk 字段映射正确
        assert chunks == [
            RetrievedChunk(
                source="a.md", section="S", text="alpha body", score=0.1
            )
        ]

    def test_top_k_override_passed_to_store(self) -> None:
        store = FakeStore([])
        r = Retriever(embedder=FakeEmbedder(), store=store, top_k=5)
        r.retrieve("q", top_k=2)
        assert store.queried_with == ([1.0, 2.0, 3.0], 2, None)

    def test_empty_hits_yields_empty_list(self) -> None:
        r = Retriever(embedder=FakeEmbedder(), store=FakeStore([]), top_k=5)
        assert r.retrieve("q") == []

    def test_missing_metadata_keys_default_to_empty(self) -> None:
        # store 命中 metadata 缺 section → RetrievedChunk.section 兜底 ""
        store = FakeStore(
            [Hit(id="a", score=0.5, metadata={"source": "a.md", "text": "t"})]
        )
        r = Retriever(embedder=FakeEmbedder(), store=store, top_k=5)
        chunk = r.retrieve("q")[0]
        assert chunk.source == "a.md"
        assert chunk.section == ""
        assert chunk.text == "t"
