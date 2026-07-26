"""向量库适配层。

store 只吃向量,不碰 embedding(embedding 在 store 外算好,见 embedding.py)。
换 DB = 换这一层的实现,与 embedding 无关——直击旧 open_store 里 embedding 与
Chroma 焊死的病根。

现有实现 ChromaStore 包 langchain-chroma,只调 by-vector 方法,绕开 Chroma
自动 embedding(构造时 embedding_function=None,已探活确认可行)。
"""

from __future__ import annotations

import shutil
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import chromadb
from langchain_chroma import Chroma
from pydantic import BaseModel

from agent_lg.errors.types import ConfigError
from agent_lg.rag.settings import RagSettings

if TYPE_CHECKING:
    from qdrant_client import QdrantClient


@dataclass(frozen=True)
class Hit:
    """store 查询命中。store 层只认 id/score/metadata,不认领域语义。

    score 是相似度(越大越近),由各 store 实现保证方向(见 VectorStore 契约)。
    """

    id: str
    score: float
    metadata: dict[str, object]  # {"source","section","text"} 由 indexer 写入


class MetadataFilter(BaseModel):
    """检索过滤条件。字段均可选；全 None = 不过滤（退化为纯 top-k）。

    source_prefix / section_prefix 是目录级 / 标题级前缀（非任意字符）。
    下推方式见各 store 实现：把前缀转成 list 字段包含该 tag 的等值匹配。
    """

    source_prefix: str | None = None
    section_prefix: str | None = None

    def is_empty(self) -> bool:
        return self.source_prefix is None and self.section_prefix is None


def _chroma_where(where: "MetadataFilter | None") -> dict | None:
    """MetadataFilter → chroma where。list 字段用 $contains（实测对 list metadata 生效）。

    两前缀都给 → $and 组合。空 filter → None（不过滤）。
    """
    if where is None or where.is_empty():
        return None
    conds: list[dict] = []
    if where.source_prefix is not None:
        conds.append({"source_prefixes": {"$contains": where.source_prefix}})
    if where.section_prefix is not None:
        conds.append({"section_prefixes": {"$contains": where.section_prefix}})
    return conds[0] if len(conds) == 1 else {"$and": conds}


def _qdrant_filter(where: "MetadataFilter | None") -> object | None:
    """MetadataFilter → qdrant Filter。list payload 用 MatchValue 做成员等值匹配。

    两前缀都给 → must（AND）。空 filter → None（不过滤）。
    """
    if where is None or where.is_empty():
        return None
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    must = []
    if where.source_prefix is not None:
        must.append(
            FieldCondition(
                key="source_prefixes", match=MatchValue(value=where.source_prefix)
            )
        )
    if where.section_prefix is not None:
        must.append(
            FieldCondition(
                key="section_prefixes", match=MatchValue(value=where.section_prefix)
            )
        )
    return Filter(must=must)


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

    def query(
        self, vector: list[float], k: int, *, where: "MetadataFilter | None" = None
    ) -> list[Hit]: ...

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

    def query(
        self, vector: list[float], k: int, *, where: "MetadataFilter | None" = None
    ) -> list[Hit]:
        chroma_where = _chroma_where(where)
        pairs = self._chroma.similarity_search_by_vector_with_relevance_scores(
            embedding=vector, k=k, filter=chroma_where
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


def _point_id(chunk_id: str) -> str:
    """16 位 hex chunk_id → 确定性 UUID 字符串(右补零到 32 位)。

    不用 int(chunk_id,16):16 位 hex 最大值 2^64-1 超 signed int64 上界,
    qdrant-client 多条序列化路径按 signed int64 处理整数 id → 溢出。
    UUID 单射、零碰撞、无溢出。原始 chunk_id 存 payload,对外仍返回原始值。
    """
    return str(uuid.UUID(hex=chunk_id.ljust(32, "0")))


# 嵌入式 QdrantClient 按 path 缓存复用。根因:嵌入式 Qdrant 对数据目录持排他
# 文件锁,同进程同路径的第二个 client 实例会抛 RuntimeError。上层真实调用模式
# 是 build_store() 建实例 A(indexer 用)→ 紧接着 build_store() 建实例 B(search
# 用),二者不 close(VectorStore Protocol 无 close 契约,ChromaStore 也不需要
# close,不能为 Qdrant 破坏对称)。按 path 复用同一底层 client 让 A/B 共享连接、
# 无锁冲突——在本层内根治,不牵连 indexer/service。server 模式(url)无文件锁,
# 不进此缓存。
_QDRANT_CLIENTS: dict[str, "QdrantClient"] = {}


def _get_qdrant_client(path: str) -> "QdrantClient":
    """按 path 缓存复用嵌入式 QdrantClient——同路径进程内共享一个 client。"""
    client = _QDRANT_CLIENTS.get(path)
    if client is None:
        from qdrant_client import QdrantClient

        client = QdrantClient(path=path)
        _QDRANT_CLIENTS[path] = client
    return client


def close_qdrant_clients() -> None:
    """显式关闭所有缓存的嵌入式 QdrantClient，释放对应数据目录的排他文件锁。

    本函数专为进程边界（如 CLI main() 退出前）设计。正常 build→search 流程下
    不需要调用（同进程内同路径 client 复用、无锁冲突）；CLI 进程退出时若不显式
    调用，嵌入式 Qdrant 的文件锁会等到 GC 的 __del__ 才释放——而解释器关闭时
    __del__ 执行时 sys.meta_path 已清空，导致 ImportError 噪音输出；且锁释放
    延迟可能让下一个立刻启动的 CLI 进程撞 RuntimeError: Storage folder is
    already accessed by another instance。

    close 失败的 client 不影响其他 client 的关闭（try/except 逐个容错）。
    关闭后从 _QDRANT_CLIENTS 中移除，防止后续同路径 _get_qdrant_client 复用
    已关闭的坏 client。
    """
    paths = list(_QDRANT_CLIENTS.keys())
    for path in paths:
        client = _QDRANT_CLIENTS.pop(path, None)
        if client is not None:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass  # 单个 close 失败不阻断其他


class QdrantStore:
    """Qdrant 向量库适配。嵌入式(path)或 server(url)由 settings 决定。

    score 契约:Qdrant Cosine similarity 本就越大越近 → 原样返回,天然符合契约。

    嵌入式模式下按 path 复用进程内共享的 QdrantClient(见 _get_qdrant_client)——
    上层无需 close 即可 build→search;fresh=True 通过 delete+create collection
    清空(在复用 client 上做,不动 path 目录、不需释放文件锁)。
    """

    def __init__(
        self, settings: RagSettings, *, fresh: bool = False, with_sparse: bool = False
    ) -> None:
        from qdrant_client.models import Distance, VectorParams

        if settings.qdrant_url:
            from qdrant_client import QdrantClient

            # server 模式无文件锁问题,不进缓存,直接 new。
            self._path: str | None = None
            self._client = QdrantClient(url=settings.qdrant_url)
        else:
            settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            self._path = str(settings.qdrant_path)
            self._client = _get_qdrant_client(self._path)
        self._collection = settings.qdrant_collection

        exists = self._client.collection_exists(self._collection)
        if fresh and exists:
            # fresh 语义:清空 collection(delete + recreate),不删/重建整个 path
            # 目录——目录级重建才需要释放文件锁,与复用 client 冲突。
            self._client.delete_collection(self._collection)
            exists = False
        if not exists:
            from qdrant_client.models import SparseVectorParams

            sparse_config = {"text": SparseVectorParams()} if with_sparse else None
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(
                    size=settings.embedding_dim, distance=Distance.COSINE
                ),
                sparse_vectors_config=sparse_config,
            )
            # 过滤字段建 keyword index（list payload 成员等值匹配用）。
            # 注：嵌入式/本地 Qdrant 下 index 是 no-op（会 warn "no effect in local
            # Qdrant"），本地无 index 也能正确过滤；index 只对 server 模式(RAG_QDRANT_URL)
            # 的匹配效率有意义。
            from qdrant_client.models import PayloadSchemaType

            for field in ("source_prefixes", "section_prefixes"):
                self._client.create_payload_index(
                    collection_name=self._collection,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )

    def add(
        self,
        ids: list[str],
        vectors: list[list[float]],
        metadatas: list[dict[str, object]],
    ) -> None:
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=_point_id(cid),
                vector=vec,
                payload={**meta, "chunk_id": cid},
            )
            for cid, vec, meta in zip(ids, vectors, metadatas)
        ]
        self._client.upsert(collection_name=self._collection, points=points)

    def query(
        self, vector: list[float], k: int, *, where: "MetadataFilter | None" = None
    ) -> list[Hit]:
        res = self._client.query_points(
            collection_name=self._collection,
            query=vector,
            limit=k,
            with_payload=True,
            query_filter=_qdrant_filter(where),
        )
        return [
            Hit(
                id=str(p.payload["chunk_id"]),
                score=float(p.score),  # Cosine similarity,原样(越大越近)
                metadata={
                    key: val for key, val in p.payload.items() if key != "chunk_id"
                },
            )
            for p in res.points
        ]

    def delete(self, ids: list[str]) -> None:
        self._client.delete(
            collection_name=self._collection,
            points_selector=[_point_id(cid) for cid in ids],
        )

    def existing_ids(self) -> set[str]:
        # scroll 全量,只拉 payload 的 chunk_id(不拉 vector)把成本压到最低。
        # 已知:Qdrant 需 scroll 全 collection,库大了比 Chroma 慢;本轮对齐行为不优化。
        out: set[str] = set()
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection,
                limit=1000,
                with_payload=True,
                with_vectors=False,
                offset=offset,
            )
            out.update(str(p.payload["chunk_id"]) for p in points)
            if offset is None:
                break
        return out

    def close(self) -> None:
        """关闭底层 client 并从缓存移除(嵌入式模式)。

        上层正常 build→search 不依赖 close(client 按 path 复用,无锁冲突)。
        close() 只为显式生命周期管理(如测试收尾)。嵌入式模式关掉后必须从
        _QDRANT_CLIENTS 移除,否则缓存里留个已关闭的 client,同路径下次复用拿到坏的。
        server 模式不在缓存里,直接关。
        """
        self._client.close()
        if self._path is not None:
            _QDRANT_CLIENTS.pop(self._path, None)

    def __enter__(self) -> "QdrantStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
