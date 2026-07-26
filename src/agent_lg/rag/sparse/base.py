"""SparseRetriever 协议 —— 词法/稀疏检索适配层,镜像 VectorStore。

换后端 = 换实现(ChromaSparseRetriever / QdrantSparseRetriever),与 dense 侧对称。
为何单开协议不复用 VectorStore:dense 的 add/query 吃向量 list[float],sparse 吃
原文本 str(BM25 在 term 空间算,喂向量无意义)。返回类型复用 store.Hit,同构 dense。
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from agent_lg.rag.store import Hit, MetadataFilter


@runtime_checkable
class SparseRetriever(Protocol):
    """词法检索适配接口。query 返回按相关性降序的 Hit,score 越大越相关
    (与 VectorStore 契约同向,好进 rrf_fuse)。异常降级由实现/调用方保证。
    """

    def index(
        self, ids: list[str], texts: list[str], metadatas: list[dict[str, object]]
    ) -> None: ...

    def query(
        self, query: str, k: int, *, where: MetadataFilter | None = None
    ) -> list[Hit]: ...

    def delete(self, ids: list[str]) -> None: ...

    def existing_ids(self) -> set[str]: ...
