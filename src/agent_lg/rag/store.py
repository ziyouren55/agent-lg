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

from agent_lg.errors.types import ConfigError
from agent_lg.rag.settings import RagSettings


@dataclass(frozen=True)
class Hit:
    """store 查询命中。store 层只认 id/score/metadata,不认领域语义。

    score 是相似度(越大越近),由各 store 实现保证方向(见 VectorStore 契约)。
    """

    id: str
    score: float
    metadata: dict[str, object]  # {"source","section","text"} 由 indexer 写入


@runtime_checkable
class VectorStore(Protocol):
    """纯向量库适配接口。换 DB = 换这一层的实现,与 embedding 无关。

    score 契约:query 返回的 Hit.score 一律是「相似度」——越大越相似,后端内单调。
    各实现负责把自己后端的原生度量转成此方向(见各实现 docstring)。不保证跨后端
    数值可比(不同度量空间),只保证方向一致 + 后端内排序正确。
    """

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
            collection_configuration={"hnsw": {"space": "cosine"}},
        )
        # cosine 配置只对新建 collection 生效;打开已存 collection 时 Chroma 忽略
        # 传入配置、沿用已存 HNSW 索引 space。旧 L2 库若不重建,query 的 1-distance
        # 会算出坏 score(L2 distance 不在 [0,2]),score 契约静默崩坏。fresh=True
        # 会重建成 cosine,无需检查;非 fresh 打开旧 L2 库则响亮失败,要求 --rebuild。
        if not fresh:
            self._require_cosine_space()

    def _require_cosine_space(self) -> None:
        # 读已存 collection 的实际 space。configuration_json 是新 chromadb 的属性,
        # 老版本可能缺失/结构不同——读不到就跳过检查,不让兜底逻辑本身阻断正常路径。
        try:
            space = self._chroma._collection.configuration_json["hnsw"]["space"]
        except (AttributeError, KeyError, TypeError):
            return
        if space != "cosine":
            raise ConfigError(
                f"检测到旧 '{space}' 空间的 Chroma 库,score 契约要求 cosine "
                "(相似度越大越近)。请用 --rebuild 重建索引。"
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
        # score 契约:返相似度(越大越近)。Chroma 给的是 cosine distance(越小越近),
        # 用 1 - distance 精确转成相似度(cosine 下 similarity = 1 - distance)。
        return [
            Hit(id=doc.id, score=1.0 - float(score), metadata=dict(doc.metadata))
            for doc, score in pairs
        ]

    def delete(self, ids: list[str]) -> None:
        self._chroma.delete(ids=ids)

    def existing_ids(self) -> set[str]:
        return set(self._chroma.get().get("ids", []))
