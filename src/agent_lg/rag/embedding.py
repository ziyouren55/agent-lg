"""embedding 适配层。

从旧 store.py 里把 OpenAIEmbeddings 拆出来,成独立一层。这一层是规划里
"embedding 模型适配层"的落脚点。与 store 层解耦:store 只吃向量,不知道
向量怎么来的。换 embedding 模型 = 换这一层的实现。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from agent_lg.rag.settings import RagSettings
from agent_lg.rag.tokenizer import count_tokens

# embedding API 单请求上限 30 万 token，留 5 万余量
# （tiktoken 计量与 API 略有出入 + 请求开销）
_MAX_BATCH_TOKENS = 250_000


@runtime_checkable
class Embedder(Protocol):
    """embedding 适配接口。结构化子类型:现有实现无需显式继承,
    fake embedder(测试用)也天然满足。"""

    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    """现有实现:OpenAI 兼容协议 embedding。凭证来自 RagSettings。

    显式包一层(而非直接用 OpenAIEmbeddings):与 store 层 ChromaStore 对称,
    未来加侧逻辑(重试/维度校验/缓存)有现成的家。内部仍复用
    langchain_openai.OpenAIEmbeddings —— 它已实现 embed_query/embed_documents,
    我们只是把它从 store 里挪出来、显式持有。

    embed_documents 按 token 预算分批，避免超过 embedding API 单请求的
    30 万 token 限制。每个 batch 单独发请求，保留输入顺序。
    """

    def __init__(self, settings: RagSettings) -> None:
        from langchain_openai import OpenAIEmbeddings

        self._impl = OpenAIEmbeddings(
            model=settings.embedding_model,
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
            check_embedding_ctx_length=False,
            model_kwargs={"encoding_format": "float"},
        )

    def embed_query(self, text: str) -> list[float]:
        return self._impl.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        batch: list[str] = []
        batch_tokens = 0

        for text in texts:
            t = count_tokens(text)
            # 检查是否需要刷新当前 batch
            if batch and batch_tokens + t > _MAX_BATCH_TOKENS:
                vectors.extend(self._impl.embed_documents(batch))
                batch, batch_tokens = [], 0

            batch.append(text)
            batch_tokens += t

        # 处理剩余的 batch
        if batch:
            vectors.extend(self._impl.embed_documents(batch))

        return vectors
