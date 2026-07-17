from __future__ import annotations

from agent_lg.rag.rewrite.multi_query import MultiQueryRewriter
from agent_lg.rag.rewrite.normalize import NormalizeRewriter


class _FakeStructured:
    def __init__(self, result=None, exc=None):
        self._result = result
        self._exc = exc
    def invoke(self, prompt):
        if self._exc is not None:
            raise self._exc
        return self._result


class _FakeChat:
    def __init__(self, structured):
        self._structured = structured
    def with_structured_output(self, schema, **kwargs):
        return self._structured


def test_normalize_returns_single_query() -> None:
    from agent_lg.rag.rewrite.models import NormalizedQuery
    r = NormalizeRewriter(_FakeChat(_FakeStructured(NormalizedQuery(query="退款政策 条件 流程"))))
    res = r.rewrite("钱能退吗")
    assert res.queries == ["退款政策 条件 流程"]
    assert res.filter is None


def test_normalize_exception_falls_back_to_original() -> None:
    r = NormalizeRewriter(_FakeChat(_FakeStructured(exc=RuntimeError("timeout"))))
    assert r.rewrite("原问题").queries == ["原问题"]  # 降级退回原 query


def test_normalize_none_falls_back() -> None:
    r = NormalizeRewriter(_FakeChat(_FakeStructured(result=None)))
    assert r.rewrite("原问题").queries == ["原问题"]


def test_multi_query_returns_variants_plus_original() -> None:
    from agent_lg.rag.rewrite.models import MultiQueries
    r = MultiQueryRewriter(
        _FakeChat(_FakeStructured(MultiQueries(queries=["取消订阅", "关闭自动续费"]))),
        count=3,
    )
    res = r.rewrite("怎么不续费")
    # 变体 + 原 query(保原 query 保证不丢原始意图),去重保序
    assert res.queries[0] == "怎么不续费"  # 原 query 锁死首位(spec 约束④)
    assert "取消订阅" in res.queries
    assert "关闭自动续费" in res.queries


def test_multi_query_empty_falls_back_to_original_only() -> None:
    from agent_lg.rag.rewrite.models import MultiQueries
    r = MultiQueryRewriter(_FakeChat(_FakeStructured(MultiQueries(queries=[]))), count=3)
    assert r.rewrite("原问题").queries == ["原问题"]  # 空变体 → 至少含原 query


def test_multi_query_exception_falls_back() -> None:
    r = MultiQueryRewriter(_FakeChat(_FakeStructured(exc=RuntimeError("x"))), count=3)
    assert r.rewrite("原问题").queries == ["原问题"]
