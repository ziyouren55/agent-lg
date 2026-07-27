from __future__ import annotations

import time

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


class _SlowStructured:
    """替身:invoke 挂起(sleep)超过 timeout 后才返回合法重排。

    验证墙钟超时:没有超时保护时 rerank 会 sleep 完拿到重排结果(≠ 原序);
    有超时时 future.result 超时 → RerankTimeoutError → 降级退回原序。
    不 mock LLMReranker 本身(守红线①),只替它的 chat model 依赖(允许的边界)。
    """
    def __init__(self, sleep_sec: float, result) -> None:
        self._sleep = sleep_sec
        self._result = result

    def invoke(self, prompt):  # noqa: ANN001, ANN201
        time.sleep(self._sleep)
        return self._result


def test_slow_llm_times_out_falls_back_to_original() -> None:
    """LLM 调用超过 timeout_sec → 退回向量原序(hang 保护,复用降级契约)。"""
    from agent_lg.rag.rerank.models import RerankOrder

    # invoke 睡 0.3s 才返回一个"会重排"的结果;timeout 设 0.05s → 必超时
    slow = _SlowStructured(sleep_sec=0.3, result=RerankOrder(order=[2, 0, 1]))
    r = LLMReranker(_FakeChat(slow), timeout_sec=0.05)
    cs = _chunks(3)
    started = time.monotonic()
    out = r.rerank("q", cs)
    elapsed = time.monotonic() - started
    assert out == cs  # 超时 → 原序(没超时会拿到 [c2,c0,c1] 重排)
    assert elapsed < 0.25  # 确实在 timeout 附近返回,没等 invoke 睡完 0.3s


def test_fast_llm_within_timeout_still_reorders() -> None:
    """未超时(invoke 快于 timeout)→ 正常重排,行为与现状一致。"""
    from agent_lg.rag.rerank.models import RerankOrder

    fast = _SlowStructured(sleep_sec=0.0, result=RerankOrder(order=[2, 0, 1]))
    r = LLMReranker(_FakeChat(fast), timeout_sec=5.0)
    out = r.rerank("q", _chunks(3))
    assert [c.text for c in out] == ["c2", "c0", "c1"]
