"""doc_search 工具单测。

doc_search 是薄壳:调 rag.search() 拿 list[RetrievedChunk],拼成 markdown。
测试 mock agent_lg.rag.search 模块(通过 sys.modules)里的 search 函数来控制结果。
"""

from __future__ import annotations

import sys

import pytest

from agent_lg.rag.models import RetrievedChunk


def _get_search_module():
    """取 agent_lg.rag.search 模块(不与 __init__ 里的同名 search 函数混淆)。"""
    import agent_lg.rag.search  # noqa: F401 — 保证 sys.modules 里有条目

    return sys.modules["agent_lg.rag.search"]


@pytest.fixture
def patch_search(monkeypatch: pytest.MonkeyPatch):
    """让 doc_search 拿到可控的 list[RetrievedChunk]。"""

    def _set(chunks: list[RetrievedChunk]) -> None:
        search_mod = _get_search_module()
        monkeypatch.setattr(search_mod, "search", lambda query, top_k=None, settings=None: chunks)

    return _set


@pytest.fixture
def rag_env(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
    monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
    monkeypatch.chdir(tmp_path)


class TestDocSearch:
    def test_returns_formatted_blocks(self, patch_search, rag_env) -> None:
        chunks = [
            RetrievedChunk(
                source="notes/a.md",
                section="Intro",
                text="actual content one",
                score=0.9,
            ),
            RetrievedChunk(
                source="notes/b.md",
                section="",
                text="actual content two",
                score=0.8,
            ),
        ]
        patch_search(chunks)
        from agent_lg.tools.doc_search import doc_search

        result = doc_search.invoke({"query": "anything", "top_k": 2})
        assert "[1] notes/a.md · Intro" in result
        assert "actual content one" in result
        assert "[2] notes/b.md" in result
        assert "actual content two" in result
        assert "---" in result  # 分隔符

    def test_empty_results(self, patch_search, rag_env) -> None:
        patch_search([])
        from agent_lg.tools.doc_search import doc_search

        result = doc_search.invoke({"query": "anything"})
        assert result == "未找到相关文档。"

    def test_chunk_without_section_omits_dot(self, patch_search, rag_env) -> None:
        # section 为空时不拼 "· section"
        chunks = [
            RetrievedChunk(
                source="x.md",
                section="",
                text="body content",
                score=0.7,
            )
        ]
        patch_search(chunks)
        from agent_lg.tools.doc_search import doc_search

        result = doc_search.invoke({"query": "anything"})
        assert "body content" in result
        assert "·" not in result

    def test_default_top_k_passes_none_to_search(self, patch_search, rag_env, monkeypatch) -> None:
        """top_k=None 透传给 search(),让 rag 层读 RAG_TOP_K 设置。"""
        captured: list[int | None] = []

        search_mod = _get_search_module()

        def _fake_search(query: str, *, top_k: int | None = None, settings=None) -> list[RetrievedChunk]:
            captured.append(top_k)
            return []

        monkeypatch.setattr(search_mod, "search", _fake_search)

        from agent_lg.tools.doc_search import doc_search

        doc_search.invoke({"query": "q"})  # 不传 top_k
        assert captured == [None]
