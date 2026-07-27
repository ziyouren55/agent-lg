"""RAG 子系统配置。

embedding 凭证独立于 LLMSettings——chat 和 embedding 可能跨供应商
(LiteLLM proxy 用户两边填一样的值,混供应商用户分别填)。

source_dirs 不在这里——build CLI 用 --source 参数传,settings 只管
"索引怎么存、embed 用什么"。
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RagSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    chroma_path: Path = Field(default=Path(".chroma"), alias="RAG_CHROMA_PATH")

    # embedding 凭证(必填)
    embedding_base_url: str = Field(..., alias="RAG_EMBEDDING_BASE_URL")
    embedding_api_key: str = Field(..., alias="RAG_EMBEDDING_API_KEY")
    embedding_model: str = Field(
        default="text-embedding-3-small", alias="RAG_EMBEDDING_MODEL"
    )
    embedding_dim: int = Field(default=1536, alias="RAG_EMBEDDING_DIM")

    # chunk 参数（token 计量，非字符——切分层用 tiktoken cl100k_base）
    chunk_size: int = Field(default=512, alias="RAG_CHUNK_SIZE")
    chunk_overlap: int = Field(default=75, alias="RAG_CHUNK_OVERLAP")

    # 召回参数
    top_k: int = Field(default=5, alias="RAG_TOP_K")

    # rerank(默认关:每次检索多一次 LLM 调用是真实成本,评测时显式开做对照)
    rerank_enabled: bool = Field(default=False, alias="RAG_RERANK_ENABLED")
    # rerank 开时的召回宽度:向量召回取 max(top_k, rerank_top_n) 条喂 rerank,
    # 精排后收窄到 top_k。宽召回是 rerank 真正提升 recall@k 的关键(否则只在
    # top_k 条内重排,提升空间有限)。仅 rerank_enabled=True 时生效。
    rerank_top_n: int = Field(default=20, alias="RAG_RERANK_TOP_N")
    # rerank LLM 调用的墙钟超时上界(秒)。同步 invoke 无超时,批量评测单次网关 hang
    # 会卡死整流程;超时退回向量原序(纯优化层降级)。网关延迟不同可调。
    rerank_timeout_sec: float = Field(default=30.0, alias="RAG_RERANK_TIMEOUT_SEC")

    # 实验开关:embedding 文本是否拼 section 前缀
    embed_with_section: bool = Field(default=False, alias="RAG_EMBED_WITH_SECTION")

    # 问题重写(默认关:每次检索多一次 LLM 调用;multi-query 还多 N 次检索)
    query_rewrite_enabled: bool = Field(default=False, alias="RAG_QUERY_REWRITE_ENABLED")
    rewrite_strategy: str = Field(default="normalize", alias="RAG_REWRITE_STRATEGY")
    # normalize | multi_query
    multi_query_count: int = Field(default=3, alias="RAG_MULTI_QUERY_COUNT")

    # 向量库后端选择
    store_backend: str = Field(default="chroma", alias="RAG_STORE_BACKEND")
    # "chroma" | "qdrant"

    # hybrid 检索(BM25 词法腿 + 向量腿 RRF 融合)。默认关:多一层索引与检索开销,
    # 评测显式开做对照(对齐 rerank/rewrite 开关纪律)。
    hybrid_enabled: bool = Field(default=False, alias="RAG_HYBRID_ENABLED")
    # Chroma 侧自建 rank_bm25 旁路索引的落盘目录(Qdrant 侧不用,走同 collection sparse)
    bm25_path: Path = Field(default=Path(".bm25"), alias="RAG_BM25_PATH")
    # sparse 腿召回宽度;0 = 复用 dense 的 fetch_k(与向量腿同宽,喂 rerank 前对齐)
    sparse_top_k: int = Field(default=0, alias="RAG_SPARSE_TOP_K")

    # Qdrant 配置(store_backend="qdrant" 时用)
    qdrant_path: Path = Field(default=Path(".qdrant"), alias="RAG_QDRANT_PATH")
    # 嵌入式本地目录
    qdrant_url: str = Field(default="", alias="RAG_QDRANT_URL")
    # server 模式 URL;非空则优先走 server,否则嵌入式 path
    qdrant_collection: str = Field(default="docs", alias="RAG_QDRANT_COLLECTION")
