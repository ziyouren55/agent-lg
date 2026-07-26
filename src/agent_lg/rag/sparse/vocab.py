"""Qdrant sparse 专属:token↔整数 id 词表 + IDF 统计 + sparse 向量编码。

Qdrant sparse vector 的 indices 必须是整数,故需 token→int 映射(Chroma 侧
rank_bm25 直接吃字符串,不需要本模块)。IDF 全局统计,query 与 doc 共用同一份
保证打分口径一致。BM25 IDF 公式与 rank_bm25 的 BM25Okapi 对齐。
"""
from __future__ import annotations

import math
from collections import Counter


class Vocab:
    """token → 稳定整数 id。新 token 追加分配递增 id。"""

    def __init__(self) -> None:
        self._t2i: dict[str, int] = {}

    def token_to_id(self, token: str) -> int:
        """取 token 的 id,不存在则追加分配。"""
        i = self._t2i.get(token)
        if i is None:
            i = len(self._t2i)
            self._t2i[token] = i
        return i

    def get_id(self, token: str) -> int | None:
        """只读查 id,不新增。"""
        return self._t2i.get(token)

    def __len__(self) -> int:
        return len(self._t2i)

    def dump(self) -> dict:
        return {"t2i": dict(self._t2i)}

    @classmethod
    def load(cls, data: dict) -> "Vocab":
        v = cls()
        v._t2i = dict(data["t2i"])
        return v


def compute_idf(corpus_tokens: list[list[str]]) -> dict[str, float]:
    """BM25 IDF:ln((N - df + 0.5)/(df + 0.5) + 1)。与 rank_bm25 BM25Okapi 同式。"""
    n = len(corpus_tokens)
    df: Counter[str] = Counter()
    for toks in corpus_tokens:
        for t in set(toks):
            df[t] += 1
    return {
        t: math.log((n - d + 0.5) / (d + 0.5) + 1)
        for t, d in df.items()
    }


def to_sparse_vector(
    tokens: list[str], vocab: Vocab, idf: dict[str, float]
) -> tuple[list[int], list[float]]:
    """一段 token → (indices, values)。value = 词频 × IDF;indices 用 vocab id。

    未在 idf 表的 token 跳过(未知词无权重)。同一 token 的 tf 累加后乘 idf。
    """
    tf: Counter[str] = Counter(tokens)
    indices: list[int] = []
    values: list[float] = []
    for token, freq in tf.items():
        weight = idf.get(token)
        if weight is None:
            continue
        indices.append(vocab.token_to_id(token))
        values.append(float(freq) * weight)
    return indices, values
