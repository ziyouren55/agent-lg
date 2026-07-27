"""vocab 词表 + IDF + sparse 向量编码:纯函数,喂真 token。"""

import math

from agent_lg.rag.sparse.vocab import Vocab, compute_idf, to_sparse_vector


def test_vocab_assigns_stable_ids():
    v = Vocab()
    assert v.token_to_id("a") == 0
    assert v.token_to_id("b") == 1
    assert v.token_to_id("a") == 0  # 已存,复用
    assert len(v) == 2


def test_vocab_get_id_readonly():
    v = Vocab()
    v.token_to_id("x")
    assert v.get_id("x") == 0
    assert v.get_id("missing") is None
    assert len(v) == 1  # get_id 不新增


def test_vocab_dump_load_roundtrip():
    v = Vocab()
    v.token_to_id("a")
    v.token_to_id("b")
    v2 = Vocab.load(v.dump())
    assert v2.get_id("a") == 0
    assert v2.get_id("b") == 1
    assert len(v2) == 2


def test_compute_idf_matches_bm25_formula():
    corpus = [["a", "b"], ["a", "c"]]  # df(a)=2, df(b)=1, df(c)=1, N=2
    idf = compute_idf(corpus)
    assert idf["a"] == math.log((2 - 2 + 0.5) / (2 + 0.5) + 1)
    assert idf["b"] == math.log((2 - 1 + 0.5) / (1 + 0.5) + 1)


def test_to_sparse_vector_tf_times_idf():
    v = Vocab()
    idf = {"a": 2.0, "b": 3.0}
    indices, values = to_sparse_vector(["a", "a", "b"], v, idf)
    # a:tf=2*idf2=4, b:tf=1*idf3=3;indices 用 vocab id
    id_a, id_b = v.get_id("a"), v.get_id("b")
    pairs = dict(zip(indices, values))
    assert pairs[id_a] == 4.0
    assert pairs[id_b] == 3.0


def test_to_sparse_vector_skips_zero_idf_and_unknown():
    v = Vocab()
    idf = {"a": 0.0, "b": 1.5}  # a 的 idf=0(全 doc 都有)→ 权重 0,可丢
    indices, values = to_sparse_vector(["a", "b", "unknown"], v, idf)
    # unknown 不在 idf → 跳过;a idf=0 → 值为 0(允许保留或丢弃,但不得报错)
    assert v.get_id("b") in indices
    assert all(val >= 0 for val in values)
