"""ChromaSparseRetriever 回环:喂真语料+真 analyzer,不 mock 被测层。"""

from pathlib import Path

from agent_lg.rag.settings import RagSettings
from agent_lg.rag.sparse.analyzer import WhitespaceAnalyzer
from agent_lg.rag.sparse.bm25_store import ChromaSparseRetriever
from agent_lg.rag.store import MetadataFilter


def _settings(tmp_path: Path) -> RagSettings:
    return RagSettings(
        embedding_base_url="http://x", embedding_api_key="k",
        bm25_path=tmp_path / "bm25",
    )


def _mk(tmp_path: Path) -> ChromaSparseRetriever:
    # 用 WhitespaceAnalyzer 保测试零 jieba 依赖、结果确定
    return ChromaSparseRetriever(_settings(tmp_path), analyzer=WhitespaceAnalyzer())


def test_index_then_query_ranks_term_match_first(tmp_path):
    r = _mk(tmp_path)
    r.index(
        ids=["c1", "c2", "c3"],
        texts=["cancel token throwIfRequested", "hello world", "token bucket rate limit"],
        metadatas=[
            {"source": "a.md", "section": "", "text": "cancel token throwIfRequested",
             "source_prefixes": ["a.md"]},
            {"source": "b.md", "section": "", "text": "hello world",
             "source_prefixes": ["b.md"]},
            {"source": "c.md", "section": "", "text": "token bucket rate limit",
             "source_prefixes": ["c.md"]},
        ],
    )
    hits = r.query("cancel token", 5)
    assert hits[0].id == "c1"  # 含 cancel+token,分最高
    # 不含 query 词的 c2(hello world,精确 0 分)不应出现在结果里
    assert "c2" not in {h.id for h in hits}
    # score 降序
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_query_filter_pushdown(tmp_path):
    r = _mk(tmp_path)
    r.index(
        ids=["c1", "c2"],
        texts=["token in docs", "token in notes"],
        metadatas=[
            {"source": "docs/a.md", "section": "", "text": "token in docs",
             "source_prefixes": ["docs", "docs/a.md"]},
            {"source": "notes/b.md", "section": "", "text": "token in notes",
             "source_prefixes": ["notes", "notes/b.md"]},
        ],
    )
    hits = r.query("token", 5, where=MetadataFilter(source_prefix="docs"))
    assert [h.id for h in hits] == ["c1"]  # 只 docs/ 下的命中


def test_existing_ids_and_rebuild_idempotent(tmp_path):
    r = _mk(tmp_path)
    payload = dict(
        ids=["c1", "c2"],
        texts=["alpha", "beta"],
        metadatas=[
            {"source": "a", "section": "", "text": "alpha", "source_prefixes": ["a"]},
            {"source": "b", "section": "", "text": "beta", "source_prefixes": ["b"]},
        ],
    )
    r.index(**payload)
    assert r.existing_ids() == {"c1", "c2"}
    # 重建同语料:id 集合不变、无重复
    r2 = _mk(tmp_path)
    r2.index(**payload)
    assert r2.existing_ids() == {"c1", "c2"}


def test_query_empty_index_returns_empty(tmp_path):
    # 未 index 直接 query → 空(降级不崩)
    r = _mk(tmp_path)
    assert r.query("anything", 5) == []
