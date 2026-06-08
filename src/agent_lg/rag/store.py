"""Chroma 持久化向量库工厂。

封装 langchain-chroma 和 langchain-openai 的 OpenAIEmbeddings,
让 indexer / doc_search 不直接依赖具体向量库实现。

未来换 vector store(qdrant / weaviate)时,改这一处即可,公开 API
仍是 open_store(settings, fresh=...) -> 一个能 add_texts /
similarity_search 的对象。
"""

from __future__ import annotations

import shutil

import chromadb
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from agent_lg.rag.settings import RagSettings


def open_store(settings: RagSettings, *, fresh: bool = False) -> Chroma:
    """打开/创建 Chroma 持久化库。

    fresh=True 删旧目录重建——build CLI --rebuild 时用,逃生通道。
    collection_name 固定 "docs",对外不暴露 collection 抽象。

    删目录前调 clear_system_cache() 释放 chromadb rust bindings 持有的
    全局连接池——否则新建同路径的库会拿到"只读"状态的旧连接。
    """
    if fresh and settings.chroma_path.exists():
        chromadb.api.client.Client.clear_system_cache()
        shutil.rmtree(settings.chroma_path)
    settings.chroma_path.mkdir(parents=True, exist_ok=True)

    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        base_url=settings.embedding_base_url,
        api_key=settings.embedding_api_key,
        check_embedding_ctx_length=False,
        model_kwargs={"encoding_format": "float"},
    )
    return Chroma(
        collection_name="docs",
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_path),
    )
