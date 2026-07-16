"""rag 包公开 API 导出验证。"""

from __future__ import annotations


def test_public_api_exports() -> None:
    import agent_lg.rag as rag

    assert hasattr(rag, "RagSettings")
    assert hasattr(rag, "BuildStats")
    assert hasattr(rag, "build_index")
    assert hasattr(rag, "search")
    assert hasattr(rag, "RetrievedChunk")
    assert hasattr(rag, "build_retriever")


def test_open_store_no_longer_exported() -> None:
    import agent_lg.rag as rag

    assert not hasattr(rag, "open_store")
