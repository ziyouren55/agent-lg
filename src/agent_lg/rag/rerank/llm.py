"""LLM listwise reranker:一次调用出重排编号序列。异常/畸形/超时→退回原序(降级)。

同步:检索链保持 sync,用 chat model 的同步 with_structured_output(...).invoke,
不复用 async 的 LlmClient.call_structured(那是 agent turn 的封装,场景不同)。

超时:同步 invoke 无超时,批量评测时单次网关 hang 会卡死整流程。用单线程
ThreadPoolExecutor + future.result(timeout) 施加墙钟硬上界,超时抛
RerankTimeoutError,由 rerank() 的降级分支接住退回原序。
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError

from agent_lg.errors.types import RerankTimeoutError
from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.rerank.models import RerankOrder
from agent_lg.rag.rerank.reorder import apply_order

logger = logging.getLogger(__name__)


class LLMReranker:
    """用 LLM 对候选 listwise 重排。构造注入 chat model 与墙钟超时上界。"""

    def __init__(self, chat_model: object, *, timeout_sec: float = 30.0) -> None:
        self._chat = chat_model
        self._timeout_sec = timeout_sec

    def rerank(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        if not chunks:
            return chunks
        try:
            order = self._call_llm(query, chunks)
        except Exception:  # noqa: BLE001 — rerank 是纯优化层,任何异常(含超时)退回原序
            logger.warning("rerank LLM 调用失败/超时,退回向量原序", exc_info=True)
            return chunks
        if order is None:
            logger.warning("rerank 解析出 None,退回向量原序")
            return chunks
        return apply_order(chunks, order)

    def _call_llm(self, query: str, chunks: list[RetrievedChunk]) -> list[int] | None:
        listing = "\n".join(
            f"[{i}] {c.text[:500]}" for i, c in enumerate(chunks)
        )
        prompt = (
            "下面是针对一个问题检索到的候选片段,每条前面是编号。请判断每条与问题的"
            "相关性,按相关性从高到低输出编号列表。只输出编号,不要改动内容,每个编号"
            f"只出现一次。\n\n问题: {query}\n\n候选片段:\n{listing}"
        )
        structured = self._chat.with_structured_output(  # type: ignore[union-attr]
            RerankOrder, method="function_calling"
        )
        # 墙钟硬上界:同步 invoke 无超时,单次网关 hang 会永久阻塞。用单线程执行器
        # + future.result(timeout) 限时。不能用 `with ThreadPoolExecutor(...)`——with
        # 退出会 join,阻塞主线程直到 hang 的调用结束,超时形同虚设;手动 shutdown(wait=False)
        # 立即释放主线程(超时后台线程无法强杀,评测一档一进程跑完即回收,可接受)。
        ex = ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(structured.invoke, prompt)
        try:
            result = fut.result(timeout=self._timeout_sec)
        except FuturesTimeoutError as exc:
            raise RerankTimeoutError(
                f"rerank LLM 调用超过 {self._timeout_sec}s 墙钟上界"
            ) from exc
        finally:
            ex.shutdown(wait=False)
        if isinstance(result, RerankOrder):
            return result.order
        return None
