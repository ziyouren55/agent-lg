"""embedding 适配层。

从旧 store.py 里把 OpenAIEmbeddings 拆出来,成独立一层。这一层是规划里
"embedding 模型适配层"的落脚点。与 store 层解耦:store 只吃向量,不知道
向量怎么来的。换 embedding 模型 = 换这一层的实现。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from agent_lg.rag.settings import RagSettings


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
        return self._impl.embed_documents(texts)
