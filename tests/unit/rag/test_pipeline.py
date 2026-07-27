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


def test_rerank_wide_fetch_then_narrow_to_top_k() -> None:
    """rerank 开 + rerank_fetch_k:宽召回 fetch_k 条喂 rerank,精排后收窄到 top_k。

    这是 rerank 真正提升 recall@k 的关键——能把原本排在第 k 名之后的相关文档提进前 k。
    """
    # store 有 6 条;top_k=3,fetch_k=6 → 应以 k=6 宽召回
    hits = [_hit(str(i), f"{i}.md", "S", f"c{i}", 1.0 - i * 0.1) for i in range(6)]
    store = FakeStore(hits)

    class PromoteLast:
        """把最后一条(原召回第 6 名)提到最前——模拟 rerank 救回排在池尾的相关文档。"""
        def rerank(self, query, chunks):
            return [chunks[-1], *chunks[:-1]]

    r = Retriever(
        embedder=FakeEmbedder(), store=store, top_k=3,
        reranker=PromoteLast(), rerank_fetch_k=6,
    )
    chunks = r.retrieve("q")
    # 1) 宽召回:store 被以 fetch_k=6 查询(不是 top_k=3)
    assert store.queried_with == ([1.0, 2.0, 3.0], 6, None)
    # 2) 精排后收窄:返回恰好 top_k=3 条
    assert len(chunks) == 3
    # 3) 原第 6 名(c5)被 rerank 提到第 1、进入了 top_3(窄召回时它根本进不来)
    assert chunks[0].text == "c5"


def test_rerank_without_fetch_k_uses_top_k_width() -> None:
    """rerank 开但 rerank_fetch_k=None:不扩召回,仍以 top_k 宽度召回(退化行为)。"""
    hits = [_hit(str(i), f"{i}.md", "S", f"c{i}", 0.9) for i in range(3)]
    store = FakeStore(hits)

    class Identity:
        def rerank(self, query, chunks):
            return chunks

    r = Retriever(
        embedder=FakeEmbedder(), store=store, top_k=3,
        reranker=Identity(), rerank_fetch_k=None,
    )
    r.retrieve("q")
    assert store.queried_with == ([1.0, 2.0, 3.0], 3, None)  # k=top_k,不扩


def test_retrieve_runs_full_chain() -> None:
    emb = FakeEmbedder()
    store = FakeStore([_hit("a", "a.md", "S", "alpha body", 0.1)])
    r = Retriever(embedder=emb, store=store, top_k=5)

    chunks = r.retrieve("what is alpha?")

    # 1) query 被 embed 过
    assert emb.seen == ["what is alpha?"]
    # 2) 向量透传给 store.query,k 用默认 top_k,where 为 None
    assert store.queried_with == ([1.0, 2.0, 3.0], 5, None)
    # 3) Hit → RetrievedChunk 字段映射正确(单腿 dense 也带融合诊断:leg_ranks/fused_score)
    assert chunks == [
        RetrievedChunk(
            source="a.md", section="S", text="alpha body", score=0.1,
            fused_score=1.0 / 60, leg_ranks={"dense": 0},
        )
    ]


def test_top_k_override_passed_to_store() -> None:
    store = FakeStore([])
    r = Retriever(embedder=FakeEmbedder(), store=store, top_k=5)
    r.retrieve("q", top_k=2)
    assert store.queried_with == ([1.0, 2.0, 3.0], 2, None)


def test_empty_hits_yields_empty_list() -> None:
    r = Retriever(embedder=FakeEmbedder(), store=FakeStore([]), top_k=5)
    assert r.retrieve("q") == []


def test_missing_metadata_keys_default_to_empty() -> None:
    # store 命中 metadata 缺 section → RetrievedChunk.section 兜底 ""
    store = FakeStore(
        [Hit(id="a", score=0.5, metadata={"source": "a.md", "text": "t"})]
    )
    r = Retriever(embedder=FakeEmbedder(), store=store, top_k=5)
    chunk = r.retrieve("q")[0]
    assert chunk.source == "a.md"
    assert chunk.section == ""
    assert chunk.text == "t"


# ── 多腿召回 + 融合 + 回归护栏 ────────────────────────────────────────────────


class FakeRewriter:
    """出 2 个 query(含原 query),验多腿召回。"""
    def __init__(self, queries: list[str]) -> None:
        self._queries = queries

    def rewrite(self, query: str):  # noqa: ANN201
        from agent_lg.rag.rewrite.base import RewriteResult
        return RewriteResult(queries=self._queries)


class MultiQueryStore:
    """按 query 向量返回不同结果——但 FakeEmbedder 对所有 query 返回同向量,
    所以这里按调用次数返回不同组,模拟多腿召回不同结果。"""
    def __init__(self, groups: list[list[Hit]]) -> None:
        self._groups = groups
        self.calls = 0

    def add(self, *a: object, **k: object) -> None:
        raise AssertionError

    def query(
        self, vector: list[float], k: int, *, where: MetadataFilter | None = None
    ) -> list[Hit]:
        g = self._groups[min(self.calls, len(self._groups) - 1)]
        self.calls += 1
        return g

    def delete(self, *a: object, **k: object) -> None:
        raise AssertionError

    def existing_ids(self) -> set[str]:
        return set()


def test_multi_query_fetches_each_and_fuses() -> None:
    """rewriter 出 2 query → store 被查 2 次 → RRF 融合去重。"""
    g1 = [_hit("a", "a.md", "S", "ta", 0.9), _hit("b", "b.md", "S", "tb", 0.8)]
    g2 = [_hit("a", "a.md", "S", "ta", 0.7), _hit("c", "c.md", "S", "tc", 0.6)]
    store = MultiQueryStore([g1, g2])
    r = Retriever(
        embedder=FakeEmbedder(), store=store, top_k=5,
        rewriter=FakeRewriter(["q1", "q2"]),
    )
    chunks = r.retrieve("orig")
    assert store.calls == 2  # 2 腿召回
    sources = [c.source for c in chunks]
    assert sources.count("a.md") == 1  # 融合去重
    assert set(sources) == {"a.md", "b.md", "c.md"}
    assert sources[0] == "a.md"  # a 两组都命中 → RRF 分最高


def test_all_legs_fail_returns_empty_not_crash() -> None:
    """multi-query 所有腿检索都抛异常 → 返回 [] 不整体崩(降级链,终审 M1)。"""
    class RaisingStore:
        def add(self, *a: object, **k: object) -> None: ...
        def query(  # noqa: ANN202
            self, vector: list[float], k: int, *, where: MetadataFilter | None = None
        ):
            raise RuntimeError("store down")
        def delete(self, *a: object, **k: object) -> None: ...
        def existing_ids(self) -> set[str]:
            return set()

    r = Retriever(
        embedder=FakeEmbedder(), store=RaisingStore(), top_k=5,
        rewriter=FakeRewriter(["q1", "q2"]),
    )
    assert r.retrieve("orig") == []  # 每腿失败被跳过,groups 空 → [],不抛


def test_rewriter_none_keeps_single_query_behavior() -> None:
    """rewriter=None → 单腿召回,行为与现状一致(回归护栏)。"""
    store = FakeStore([_hit("a", "a.md", "S", "first", 0.9)])
    r = Retriever(embedder=FakeEmbedder(), store=store, top_k=5, rewriter=None)
    chunks = r.retrieve("q")
    assert store.queried_with == ([1.0, 2.0, 3.0], 5, None)  # 单次,k=top_k
    assert [c.text for c in chunks] == ["first"]


def test_same_source_section_multiple_chunks_not_collapsed() -> None:
    """同 source+section 的多个 chunk(长 section 切成多块)不被融合去重折叠。

    回归护栏(终审 C1):去重键曾是 (source,section) → chunk 级不唯一 → 单 query
    返回同章节多 chunk 时被静默折叠成 1 条,破坏 rewriter=None 现状行为。
    改用 (source,section,text) 后,数量必须保持。
    """
    # 同一文档同一 section 的 3 个不同 chunk(section 恒等,text 不同)
    store = FakeStore([
        _hit("c1", "a.md", "S", "块1", 0.9),
        _hit("c2", "a.md", "S", "块2", 0.8),
        _hit("c3", "a.md", "S", "块3", 0.7),
    ])
    r = Retriever(embedder=FakeEmbedder(), store=store, top_k=5, rewriter=None)
    chunks = r.retrieve("q")
    assert len(chunks) == 3  # 3 块都保留,不折叠
    assert [c.text for c in chunks] == ["块1", "块2", "块3"]


# ── sparse 腿 ─────────────────────────────────────────────────────────────────


def test_sparse_leg_results_enter_fusion():
    # 注入 fake dense + fake sparse,断言 sparse 命中进了最终结果
    from agent_lg.rag.pipeline import Retriever
    from agent_lg.rag.store import Hit

    class _FakeEmbedder:
        def embed_query(self, q):
            return [0.1, 0.2]

    class _FakeStore:
        def query(self, vector, k, *, where=None):
            return [Hit(id="d1", score=0.9,
                        metadata={"source": "dense.md", "section": "", "text": "dense hit"})]

    class _FakeSparse:
        def query(self, query, k, *, where=None):
            return [Hit(id="s1", score=5.0,
                        metadata={"source": "sparse.md", "section": "", "text": "sparse hit"})]

    r = Retriever(embedder=_FakeEmbedder(), store=_FakeStore(), top_k=5, sparse=_FakeSparse())
    out = r.retrieve("q")
    sources = {c.source for c in out}
    assert "dense.md" in sources
    assert "sparse.md" in sources  # sparse 腿进了融合


def test_sparse_leg_failure_degrades_to_dense():
    from agent_lg.rag.pipeline import Retriever
    from agent_lg.rag.store import Hit

    class _FakeEmbedder:
        def embed_query(self, q):
            return [0.1, 0.2]

    class _FakeStore:
        def query(self, vector, k, *, where=None):
            return [Hit(id="d1", score=0.9,
                        metadata={"source": "dense.md", "section": "", "text": "dense hit"})]

    class _BoomSparse:
        def query(self, query, k, *, where=None):
            raise RuntimeError("sparse down")

    r = Retriever(embedder=_FakeEmbedder(), store=_FakeStore(), top_k=5, sparse=_BoomSparse())
    out = r.retrieve("q")  # 不崩
    assert {c.source for c in out} == {"dense.md"}  # dense 照常


def test_no_sparse_behaves_as_before():
    # sparse=None 时行为与现状一致(单腿 dense 透传)
    from agent_lg.rag.pipeline import Retriever
    from agent_lg.rag.store import Hit

    class _FakeEmbedder:
        def embed_query(self, q):
            return [0.1, 0.2]

    class _FakeStore:
        def query(self, vector, k, *, where=None):
            return [Hit(id="d1", score=0.9,
                        metadata={"source": "dense.md", "section": "", "text": "hit"})]

    r = Retriever(embedder=_FakeEmbedder(), store=_FakeStore(), top_k=5)
    out = r.retrieve("q")
    assert [c.source for c in out] == ["dense.md"]


# ── 融合诊断字段(leg_names 由 pipeline 传入)──────────────────────────────────


def test_diagnostics_leg_names_dense_and_bm25():
    """dense 腿标 'dense'、sparse 腿标 'bm25' → chunk.leg_ranks 用语义腿名。"""
    from agent_lg.rag.pipeline import Retriever
    from agent_lg.rag.store import Hit

    class _FakeEmbedder:
        def embed_query(self, q):
            return [0.1, 0.2]

    class _FakeStore:
        def query(self, vector, k, *, where=None):
            return [Hit(id="d1", score=0.9,
                        metadata={"source": "dense.md", "section": "", "text": "dense hit"})]

    class _FakeSparse:
        def query(self, query, k, *, where=None):
            return [Hit(id="s1", score=5.0,
                        metadata={"source": "sparse.md", "section": "", "text": "sparse hit"})]

    r = Retriever(embedder=_FakeEmbedder(), store=_FakeStore(), top_k=5, sparse=_FakeSparse())
    out = r.retrieve("q")
    by_src = {c.source: c for c in out}
    assert by_src["dense.md"].leg_ranks == {"dense": 0}
    assert by_src["sparse.md"].leg_ranks == {"bm25": 0}
    # fused_score 被填(真实排序键)
    assert by_src["dense.md"].fused_score is not None


def test_diagnostics_multi_query_dense_legs_named_dense():
    """multi-query 多条 dense 腿都标 'dense' → 同 chunk 命中多腿合并成一个 dense。"""
    g1 = [_hit("a", "a.md", "S", "ta", 0.9)]  # a dense#0
    g2 = [_hit("x", "x.md", "S", "tx", 0.8), _hit("a", "a.md", "S", "ta", 0.7)]  # a dense#1
    store = MultiQueryStore([g1, g2])
    r = Retriever(
        embedder=FakeEmbedder(), store=store, top_k=5,
        rewriter=FakeRewriter(["q1", "q2"]),
    )
    out = r.retrieve("orig")
    by_src = {c.source: c for c in out}
    assert by_src["a.md"].leg_ranks == {"dense": 0}  # min(0, 1),合并成单个 dense
