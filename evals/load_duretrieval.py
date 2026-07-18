"""DuRetrieval(C-MTEB 中文百科长文检索)→ 本项目评测集 + 独立索引。

一次性脚本(非产品码,不进测试/CI)。目的:引入业界标准的**中文百科长文**检索
基准,给 RAG(rerank/重写)一个可对标、样本量足(~300 query)的评测,补足
mydocs 合成集样本少 + 问法贴合文档的局限。

数据源(hf-mirror):
- C-MTEB/DuRetrieval:corpus(10 万篇长文 id/text)+ queries(id/text)
- C-MTEB/DuRetrieval-qrels:dev(qid/pid/score)人工标注

做法(子库策略,避免 build 全部 10 万篇):
1. 采样 N 个在 qrels 有标注的 query。
2. 入库文档 = 这些 query 的正确 pid(相关文档)+ 随机干扰文档,凑到 ~POOL 篇。
3. 每篇文档当**一个 chunk 直接入库**(DuRetrieval 本就是段落级长文,不再切分——
   切分会破坏 doc-id 对应)。source=文档 id,section="",text=正文。
4. build 进**独立 collection**(不污染现有 mydocs 索引)。
5. queries/qrels 转成 evals/datasets/<name>/{queries,qrels,manifest}.jsonl,
   match_mode=source(对应 doc-id 匹配)。

用法(独立 collection 隔离,build + 评测都指向它):
    set -a; source .env; set +a
    export HF_ENDPOINT=https://hf-mirror.com
    export RAG_QDRANT_COLLECTION=duretrieval   # 关键:隔离,别污染 mydocs
    uv run python -m evals.load_duretrieval --name duretrieval --num-queries 300 --pool 5000
    # 评测时同样 export RAG_QDRANT_COLLECTION=duretrieval
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

from agent_lg.rag.service import build_embedder, build_store
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import close_qdrant_clients

_SEED = 42  # 固定随机种子,采样可复现
_MAX_TOKENS = 8000  # embedding 模型单条上限 8192,留余量截断超长文档


def _truncate(text: str, max_tokens: int = _MAX_TOKENS) -> str:
    """按 token 截断超长文档(百科长文偶有超 embedding 上限的条目)。

    截断只影响长尾正文,不影响 doc-id 匹配(评测靠语义命中文档,前 8000 token 足够)。
    用 cl100k_base(与项目 tokenizer 一致)精确截。
    """
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    toks = enc.encode(text)
    if len(toks) <= max_tokens:
        return text
    return enc.decode(toks[:max_tokens])


def _load_raw() -> tuple[dict[str, str], dict[str, str], list[tuple[str, str]]]:
    """从 hf-mirror 加载 corpus/queries/qrels。返回 (corpus_map, query_map, qrel_pairs)。"""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from datasets import load_dataset

    corpus_ds = load_dataset("C-MTEB/DuRetrieval")["corpus"]
    query_ds = load_dataset("C-MTEB/DuRetrieval")["queries"]
    qrels_ds = load_dataset("C-MTEB/DuRetrieval-qrels")["dev"]

    corpus_map = {str(r["id"]): str(r["text"]) for r in corpus_ds}
    query_map = {str(r["id"]): str(r["text"]) for r in query_ds}
    # qrels:只保留 score>0 的正样本
    qrel_pairs = [
        (str(r["qid"]), str(r["pid"]))
        for r in qrels_ds
        if int(r["score"]) > 0
    ]
    return corpus_map, query_map, qrel_pairs


def _sample(
    corpus_map: dict[str, str],
    query_map: dict[str, str],
    qrel_pairs: list[tuple[str, str]],
    *,
    num_queries: int,
    pool: int,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], set[str]]:
    """采样 query + 组子库文档池。

    返回 (sampled_queries[(qid,text)], sampled_qrels[(qid,pid)], doc_pool_ids)。
    """
    rng = random.Random(_SEED)
    # 按 qid 聚合相关文档
    qid_to_pids: dict[str, list[str]] = {}
    for qid, pid in qrel_pairs:
        qid_to_pids.setdefault(qid, []).append(pid)
    # 只保留 corpus/query 里都存在的 qid
    valid_qids = [
        q for q in qid_to_pids
        if q in query_map and all(p in corpus_map for p in qid_to_pids[q])
    ]
    rng.shuffle(valid_qids)
    chosen_qids = valid_qids[:num_queries]

    # 相关文档(必入库)
    relevant_pids: set[str] = set()
    sampled_qrels: list[tuple[str, str]] = []
    for qid in chosen_qids:
        for pid in qid_to_pids[qid]:
            relevant_pids.add(pid)
            sampled_qrels.append((qid, pid))

    # 干扰文档:从 corpus 随机补到 pool 大小
    doc_pool: set[str] = set(relevant_pids)
    all_ids = list(corpus_map.keys())
    rng.shuffle(all_ids)
    for did in all_ids:
        if len(doc_pool) >= pool:
            break
        doc_pool.add(did)

    sampled_queries = [(qid, query_map[qid]) for qid in chosen_qids]
    return sampled_queries, sampled_qrels, doc_pool


def _build_index(corpus_map: dict[str, str], doc_pool: set[str], settings: RagSettings) -> int:
    """把 doc_pool 里的文档每篇当一个 chunk 直接入库(独立 collection)。返回入库数。"""
    embedder = build_embedder(settings)
    store = build_store(settings, fresh=True)  # fresh:重建 collection,清掉旧内容

    ids = list(doc_pool)
    # 按 token 截断超长文档(embedding 上限 8192);metadata.text 也用截断后的正文
    texts = [_truncate(corpus_map[i]) for i in ids]
    # 每篇一个 chunk:source=doc id(match_mode=source 对应),section="",text=正文
    metadatas: list[dict[str, object]] = [
        {"source": i, "section": "", "text": t} for i, t in zip(ids, texts)
    ]
    # 分批 embedding(embedder 内部按 token 预算再分批)
    batch = 256
    total = 0
    for start in range(0, len(ids), batch):
        chunk_ids = ids[start : start + batch]
        chunk_texts = texts[start : start + batch]
        vectors = embedder.embed_documents(chunk_texts)
        store.add(
            ids=chunk_ids,
            vectors=vectors,
            metadatas=metadatas[start : start + batch],
        )
        total += len(chunk_ids)
        print(f"   入库 {total}/{len(ids)}…", file=sys.stderr)
    return total


def _write_dataset(
    name: str,
    queries: list[tuple[str, str]],
    qrels: list[tuple[str, str]],
) -> Path:
    """写 evals/datasets/<name>/。source=文档 id,match_mode=source。"""
    out = Path("evals/datasets") / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "name": name,
                "match_mode": "source",
                "note": (
                    "C-MTEB/DuRetrieval(中文百科长文)采样。source=文档 id。"
                    "人工标注 qrels。需配 RAG_QDRANT_COLLECTION=duretrieval 独立索引。"
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    with (out / "queries.jsonl").open("w", encoding="utf-8") as fq:
        for qid, text in queries:
            fq.write(json.dumps({"query_id": qid, "question": text}, ensure_ascii=False) + "\n")
    with (out / "qrels.jsonl").open("w", encoding="utf-8") as fr:
        for qid, pid in qrels:
            fr.write(
                json.dumps(
                    {"query_id": qid, "source": pid, "section": "", "grade": 1},
                    ensure_ascii=False,
                )
                + "\n"
            )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="DuRetrieval → 评测集 + 独立索引")
    parser.add_argument("--name", default="duretrieval")
    parser.add_argument("--num-queries", type=int, default=300)
    parser.add_argument("--pool", type=int, default=5000, help="子库文档数(相关+干扰)")
    parser.add_argument("--skip-build", action="store_true", help="只写数据集,不 build 索引")
    args = parser.parse_args()

    settings = RagSettings()
    if "duretrieval" not in settings.qdrant_collection.lower():
        print(
            f"⚠️ 当前 RAG_QDRANT_COLLECTION={settings.qdrant_collection},"
            "建议 export RAG_QDRANT_COLLECTION=duretrieval 隔离,避免污染现有索引。",
            file=sys.stderr,
        )

    print("📥 从 hf-mirror 加载 DuRetrieval…", file=sys.stderr)
    corpus_map, query_map, qrel_pairs = _load_raw()
    print(f"   corpus={len(corpus_map)} queries={len(query_map)} qrel_pairs={len(qrel_pairs)}", file=sys.stderr)

    queries, qrels, doc_pool = _sample(
        corpus_map, query_map, qrel_pairs,
        num_queries=args.num_queries, pool=args.pool,
    )
    print(f"🎯 采样 {len(queries)} query,qrels {len(qrels)} 条,子库 {len(doc_pool)} 篇", file=sys.stderr)

    if not args.skip_build:
        print("🔨 build 独立索引(fresh)…", file=sys.stderr)
        try:
            n = _build_index(corpus_map, doc_pool, settings)
        finally:
            close_qdrant_clients()
        print(f"   入库 {n} 篇", file=sys.stderr)

    out = _write_dataset(args.name, queries, qrels)
    print(f"\n✅ 数据集写到: {out}", file=sys.stderr)
    print(f"   评测: RAG_QDRANT_COLLECTION={settings.qdrant_collection} "
          f"uv run python -m agent_lg.evals retrieval --dataset {args.name}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
