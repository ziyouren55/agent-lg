"""RagSource 单测——验 _enabled() 三层探测语义。

不验真实 doc_search 加载(由 test_doc_search.py 覆盖);只验 RagSource
什么时候返回 [],什么时候返回非空 list。
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def clean_rag_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """清掉 RAG_* env 并 cd 到没有 .env 的临时目录。"""
    for k in (
        "RAG_EMBEDDING_BASE_URL",
        "RAG_EMBEDDING_API_KEY",
        "RAG_CHROMA_PATH",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)


class TestRagSource:
    def test_no_chroma_dir_returns_empty(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clean_rag_env
    ) -> None:
        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
        monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / "missing"))

        from agent_lg.tools.registry import RagSource

        import asyncio

        tools = asyncio.run(RagSource().load())
        assert tools == []

    def test_no_creds_returns_empty(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clean_rag_env
    ) -> None:
        # chroma 目录存在,但 API key 缺
        chroma = tmp_path / ".chroma"
        chroma.mkdir()
        monkeypatch.setenv("RAG_CHROMA_PATH", str(chroma))

        from agent_lg.tools.registry import RagSource

        import asyncio

        tools = asyncio.run(RagSource().load())
        assert tools == []

    def test_all_set_returns_doc_search(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, clean_rag_env
    ) -> None:
        chroma = tmp_path / ".chroma"
        chroma.mkdir()
        monkeypatch.setenv("RAG_CHROMA_PATH", str(chroma))
        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")

        from agent_lg.tools.registry import RagSource

        import asyncio

        tools = asyncio.run(RagSource().load())
        assert len(tools) == 1
        assert tools[0].name == "doc_search"

    def test_name_is_rag(self) -> None:
        from agent_lg.tools.registry import RagSource

        assert RagSource().name == "rag"
