"""doc_search 工具单测。

不调真实 store——mock open_store 返回固定 docs 验返回字符串格式。
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.documents import Document


class FakeStore:
    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs
        self.last_query: str | None = None
        self.last_k: int | None = None

    def similarity_search(self, query: str, k: int) -> list[Document]:
        self.last_query = query
        self.last_k = k
        return self.docs[:k]


@pytest.fixture
def patch_store(monkeypatch: pytest.MonkeyPatch):
    """让 doc_search 拿到一个可控 FakeStore。"""

    def _set(docs: list[Document]) -> FakeStore:
        store = FakeStore(docs)
        from agent_lg.tools import doc_search as ds_mod

        monkeypatch.setattr(ds_mod, "open_store", lambda settings, *, fresh: store)
        return store

    return _set


@pytest.fixture
def rag_env(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.chdir(tmp_path)


class TestDocSearch:
    def test_returns_formatted_blocks(self, patch_store, rag_env) -> None:
        docs = [
            Document(
                page_content="ignored embedding text",
                metadata={
                    "source": "notes/a.md",
                    "section": "Intro",
                    "text": "actual content one",
                },
            ),
            Document(
                page_content="ignored",
                metadata={
                    "source": "notes/b.md",
                    "section": "",
                    "text": "actual content two",
                },
            ),
        ]
        patch_store(docs)
        from agent_lg.tools.doc_search import doc_search

        result = doc_search.invoke({"query": "anything", "top_k": 2})
        assert "[1] notes/a.md · Intro" in result
        assert "actual content one" in result
        assert "[2] notes/b.md" in result
        assert "actual content two" in result
        assert "---" in result  # 分隔符

    def test_empty_results(self, patch_store, rag_env) -> None:
        patch_store([])
        from agent_lg.tools.doc_search import doc_search

        result = doc_search.invoke({"query": "anything"})
        assert result == "未找到相关文档。"

    def test_falls_back_to_page_content_when_no_metadata_text(
        self, patch_store, rag_env
    ) -> None:
        # 老库 / 异常情况:metadata 没存 text 字段 → 回退到 page_content
        docs = [
            Document(
                page_content="page content body",
                metadata={"source": "x.md", "section": "S"},
            )
        ]
        patch_store(docs)
        from agent_lg.tools.doc_search import doc_search

        result = doc_search.invoke({"query": "anything"})
        assert "page content body" in result

    def test_default_top_k_uses_settings(
        self, patch_store, rag_env, monkeypatch
    ) -> None:
        monkeypatch.setenv("RAG_TOP_K", "3")
        docs = [
            Document(
                page_content=f"d{i}",
                metadata={"source": f"{i}.md", "section": "", "text": f"d{i}"},
            )
            for i in range(10)
        ]
        store = patch_store(docs)
        from agent_lg.tools.doc_search import doc_search

        doc_search.invoke({"query": "q"})  # 不传 top_k
        assert store.last_k == 3
