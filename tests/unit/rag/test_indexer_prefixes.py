"""验证 indexer 把派生前缀字段写进 store metadata。

包括两部分测试:
1. 单元测试(FakeStore):验证有标题的 chunk 存了 source_prefixes 和 section_prefixes
2. 回归测试(真实 ChromaStore):验证无标题 txt 文件不会因空 section_prefixes 被跳过
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent_lg.rag.indexer import build_index
from agent_lg.rag.settings import RagSettings


class _RecordingStore:
    """记录 add 收到的 metadata 的假 store(只为断言 indexer 写了什么)。"""

    def __init__(self):
        self.added_meta = []

    def existing_ids(self):
        return set()

    def add(self, ids, vectors, metadatas):
        self.added_meta.extend(metadatas)

    def delete(self, ids):
        pass


class _FakeEmbedder:
    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text):
        return [0.1, 0.2, 0.3]


class TestIndexerStoresPrefixFields:
    """单元测试:验证 indexer 存派生字段(有标题的 chunk)。"""

    def test_indexer_stores_source_and_section_prefixes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """验证有标题 chunk 的 source_prefixes/section_prefixes 被存入 metadata。"""
        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
        src = tmp_path / "docs"
        (src / "specs").mkdir(parents=True)
        (src / "specs" / "a.md").write_text("# 设计\n\n正文。\n", encoding="utf-8")

        from agent_lg.rag import indexer as idx

        store = _RecordingStore()
        monkeypatch.setattr(idx, "build_store", lambda s, fresh=False: store)
        monkeypatch.setattr(idx, "build_embedder", lambda s: _FakeEmbedder())

        idx.build_index([src], settings=RagSettings(), rebuild=True)

        assert store.added_meta, "indexer 应至少 add 一个 chunk"
        m = store.added_meta[0]
        assert m["source_prefixes"] == ["specs", "specs/a.md"]
        # section 由 MarkdownParser 得出，含 "设计"
        assert "设计" in m["section_prefixes"]


class TestIndexerEmptySectionRegression:
    """回归测试:验证无标题 txt 文件(空 section)不被跳过。

    这是关键的回归防护:
    - 无标题 chunk (section="") 时,section_prefixes("") 返回 []
    - Chroma 拒绝空 list 的 metadata 值
    - 若 indexer 无条件存 [] → Chroma.add 抛异常 → per-file except 吞掉 → 文件被跳过
    - 本测必须用真实 ChromaStore(不是 FakeStore)来捕捉这个异常
    - 修复后:empty 字段被省略,Chroma.add 成功,indexed chunk 数 > 0
    """

    def test_no_heading_file_indexed_with_real_chroma(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """验证无标题 .txt 不被跳过,added > 0。"""
        monkeypatch.setenv("RAG_EMBEDDING_BASE_URL", "https://x.com/v1")
        monkeypatch.setenv("RAG_EMBEDDING_API_KEY", "sk-x")
        monkeypatch.setenv("RAG_STORE_BACKEND", "chroma")
        monkeypatch.setenv("RAG_CHROMA_PATH", str(tmp_path / ".chroma"))
        monkeypatch.setenv("RAG_EMBEDDING_DIM", "3")

        src = tmp_path / "docs"
        src.mkdir(parents=True)
        # 纯文本文件，无标题(section 会是 "")
        (src / "plain.txt").write_text("这是纯文本，没有标题。\n", encoding="utf-8")

        from agent_lg.rag import indexer as idx

        # Mock embedder 避免真实 API 调用
        monkeypatch.setattr(idx, "build_embedder", lambda s: _FakeEmbedder())

        # 用真实 ChromaStore(通过 build_store)
        stats = idx.build_index([src], settings=RagSettings(), rebuild=True)

        # 关键断言:无标题文件不被跳过
        assert stats.added > 0, (
            "无标题 .txt 应被索引成功(added>0)，不应因空 section_prefixes 被跳过"
        )
