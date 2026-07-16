"""向量库适配层。

store 只吃向量,不碰 embedding(embedding 在 store 外算好,见 embedding.py)。
换 DB = 换这一层的实现,与 embedding 无关——直击旧 open_store 里 embedding 与
Chroma 焊死的病根。

现有实现 ChromaStore 包 langchain-chroma,只调 by-vector 方法,绕开 Chroma
自动 embedding(构造时 embedding_function=None,已探活确认可行)。
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import chromadb
from langchain_chroma import Chroma

from agent_lg.rag.settings import RagSettings


@dataclass(frozen=True)
class Hit:
    """store 查询命中。store 层只认 id/score/metadata,不认领域语义。"""

    id: str
    score: float
    metadata: dict[str, object]  # {"source","section","text"} 由 indexer 写入


@runtime_checkable
class VectorStore(Protocol):
    """纯向量库适配接口。换 DB = 换这一层的实现,与 embedding 无关。"""

    def add(
        self,
        ids: list[str],
        vectors: list[list[float]],
        metadatas: list[dict[str, object]],
    ) -> None: ...

    def query(self, vector: list[float], k: int) -> list[Hit]: ...

    def delete(self, ids: list[str]) -> None: ...

    def existing_ids(self) -> set[str]: ...  # indexer 增量 diff 用


class ChromaStore:
    """现有实现:包 langchain_chroma.Chroma,只调 by-vector 方法。

    构造时 embedding_function=None —— 只用 by-vector 方法,不走 Chroma 自动
    embedding(探活已确认 langchain-chroma 允许 None,见 plan Global Constraints)。
    """

    def __init__(self, settings: RagSettings, *, fresh: bool = False) -> None:
        # fresh 删目录重建逻辑从旧 open_store 挪来:删前 clear_system_cache()
        # 释放 chromadb rust bindings 全局连接池,否则新建同路径库拿到只读旧连接。
        if fresh and settings.chroma_path.exists():
            chromadb.api.client.Client.clear_system_cache()
            shutil.rmtree(settings.chroma_path)
        settings.chroma_path.mkdir(parents=True, exist_ok=True)
        self._chroma = Chroma(
            collection_name="docs",
            embedding_function=None,
            persist_directory=str(settings.chroma_path),
        )

    def add(
        self,
        ids: list[str],
        vectors: list[list[float]],
        metadatas: list[dict[str, object]],
    ) -> None:
        # 直接塞算好的向量,绕开自动 embedding。documents 存正文(chromadb 要求)。
        self._chroma._collection.add(
            ids=ids,
            embeddings=vectors,
            documents=[str(m["text"]) for m in metadatas],
            metadatas=metadatas,
        )

    def query(self, vector: list[float], k: int) -> list[Hit]:
        pairs = self._chroma.similarity_search_by_vector_with_relevance_scores(
            embedding=vector, k=k
        )
        return [
            Hit(id=doc.id, score=float(score), metadata=dict(doc.metadata))
            for doc, score in pairs
        ]

    def delete(self, ids: list[str]) -> None:
        self._chroma.delete(ids=ids)

    def existing_ids(self) -> set[str]:
        return set(self._chroma.get().get("ids", []))
