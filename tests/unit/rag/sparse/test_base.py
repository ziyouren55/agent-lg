"""SparseRetriever 协议:runtime_checkable + 契约结构。"""

from agent_lg.rag.sparse.base import SparseRetriever
from agent_lg.rag.store import Hit, MetadataFilter


class _FakeSparse:
    def index(self, ids, texts, metadatas):
        return None

    def query(self, query, k, *, where=None):
        return [Hit(id="a", score=1.0, metadata={"source": "s", "section": "", "text": "t"})]

    def delete(self, ids):
        return None

    def existing_ids(self):
        return {"a"}


def test_fake_satisfies_protocol():
    assert isinstance(_FakeSparse(), SparseRetriever)


def test_query_returns_hits():
    hits = _FakeSparse().query("q", 5, where=MetadataFilter())
    assert hits[0].score == 1.0
