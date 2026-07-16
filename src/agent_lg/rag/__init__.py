"""RAG 子系统:本地文档向量检索。

公开 API:
- RagSettings:配置(env 驱动)
- Hit:向量检索命中结果
- VectorStore:纯向量库适配接口(Protocol)
- ChromaStore:Chroma 实现(embedding 在外部算好传入)
- BuildStats:build 输出统计
- build_index:离线增量索引构建
"""

from agent_lg.rag.indexer import BuildStats, build_index
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import ChromaStore, Hit, VectorStore

__all__ = [
    "BuildStats",
    "ChromaStore",
    "Hit",
    "RagSettings",
    "VectorStore",
    "build_index",
]
