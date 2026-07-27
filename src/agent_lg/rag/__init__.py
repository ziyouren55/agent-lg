"""RAG 子系统:本地文档向量检索。

公开 API:
- RagSettings:配置(env 驱动)
- Hit:向量检索命中结果
- VectorStore:纯向量库适配接口(Protocol)
- ChromaStore:Chroma 实现(embedding 在外部算好传入)
- BuildStats:build 输出统计
- build_index:离线增量索引构建
- search:面向消费者的检索入口(query -> list[RetrievedChunk])
- RetrievedChunk:结构化检索结果
- build_retriever:集中装配工厂(切 DB/embedding 的唯一开关点)

注:`search` 走模块级 __getattr__ 惰性导出 —— 否则 import 本包时会预加载
agent_lg.rag.search 子模块,而 `python -m agent_lg.rag.search` 又要把同一子模块
当 __main__ 执行,runpy 会报 "found in sys.modules ... prior to execution" 的
RuntimeWarning。惰性导出让 import 本包时不碰 search 子模块,消除该警告;顺带
避免 import agent_lg.rag 就连带拉起 langchain/chroma。
"""

from typing import TYPE_CHECKING, Any

from agent_lg.rag.indexer import BuildStats, build_index
from agent_lg.rag.models import RetrievedChunk
from agent_lg.rag.service import build_retriever
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.sparse.base import SparseRetriever
from agent_lg.rag.store import ChromaStore, Hit, VectorStore

if TYPE_CHECKING:
    from agent_lg.rag.search import search

__all__ = [
    "BuildStats",
    "ChromaStore",
    "Hit",
    "RagSettings",
    "RetrievedChunk",
    "SparseRetriever",
    "VectorStore",
    "build_index",
    "build_retriever",
    "search",
]


def __getattr__(name: str) -> Any:
    """惰性导出 search:import 本包时不预加载 search 子模块(见模块 docstring)。"""
    if name == "search":
        from agent_lg.rag.search import search

        return search
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
