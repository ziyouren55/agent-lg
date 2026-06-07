"""RAG 子系统:本地文档向量检索。

公开 API:
- RagSettings:配置(env 驱动)
- BuildStats:build 输出统计
- build_index:离线增量索引构建
- open_store:Chroma 持久化库工厂(给 doc_search 工具用)
"""

from agent_lg.rag.indexer import BuildStats, build_index
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import open_store

__all__ = [
    "BuildStats",
    "RagSettings",
    "build_index",
    "open_store",
]
