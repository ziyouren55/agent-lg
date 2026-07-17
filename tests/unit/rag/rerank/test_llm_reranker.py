from __future__ import annotations

from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.rerank.llm import LLMReranker


def _chunks(n: int) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(source=f"{i}.md", section="", text=f"c{i}", score=0.5)
        for i in range(n)
    ]


class _FakeStructured:
    """替身:模拟 chat.with_structured_output(...).invoke 的返回或抛异常。"""
    def __init__(self, result=None, exc=None):
        self._result = result
        self._exc = exc
    def invoke(self, prompt):
        if self._exc is not None:
            raise self._exc
        return self._result


class _FakeChat:
    """替身 chat model:with_structured_output 返回 _FakeStructured。"""
    def __init__(self, structured):
        self._structured = structured
    def with_structured_output(self, schema, **kwargs):
        return self._structured


def _reranker(structured) -> LLMReranker:
    return LLMReranker(_FakeChat(structured))


def test_normal_reorder() -> None:
    from agent_lg.rag.rerank.models import RerankOrder
    r = _reranker(_FakeStructured(result=RerankOrder(order=[2, 0, 1])))
    out = r.rerank("q", _chunks(3))
    assert [c.text for c in out] == ["c2", "c0", "c1"]


def test_llm_exception_falls_back_to_original() -> None:
    """LLM 抛异常 → 原序,不抛(降级契约)。"""
    r = _reranker(_FakeStructured(exc=RuntimeError("timeout")))
    cs = _chunks(3)
    assert r.rerank("q", cs) == cs


def test_none_result_falls_back() -> None:
    """structured output 出 None → 原序。"""
    r = _reranker(_FakeStructured(result=None))
    cs = _chunks(3)
    assert r.rerank("q", cs) == cs


def test_partial_order_appends_missing() -> None:
    from agent_lg.rag.rerank.models import RerankOrder
    r = _reranker(_FakeStructured(result=RerankOrder(order=[2])))
    out = r.rerank("q", _chunks(3))
    assert [c.text for c in out] == ["c2", "c0", "c1"]


def test_empty_chunks_returns_empty() -> None:
    r = _reranker(_FakeStructured(result=None))
    assert r.rerank("q", []) == []
