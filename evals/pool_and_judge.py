"""qrels 单答案 → 多答案黄金集升级脚本(pooling + LLM relevance judgment)。

非产品码,不进测试/CI(对齐 synth_dataset.py / synth_realistic.py 定位)。

动机:三个 mydocs 数据集都是单答案 qrels(每题只标 1 个正确文档)。现实中一题常有多篇
相关文档,单答案 qrels 会把"检索到另一篇同样相关的文档"误判为未命中——对 hybrid/rerank
不公平(它们靠捞回真相关但没被标的文档,反而扣分)。

方法(标准 TREC pooling + relevance judgment):
1. 对每题 question,用现有索引跑宽召回(hybrid 开,top pool_k)建候选文档池(source 级去重)。
2. 对每个候选,LLM **判定**(不是生成)"这篇文档能否回答该问题?"→ {relevant, grade}。
   只让 LLM 对真实存在的候选做二元/分级判定,不让它凭空想相关文档(避免引噪)。
3. 原单答案文档强制保留(已知真值,grade≥原值)。
4. 输出候选 qrels 到 qrels.candidate.jsonl,**不覆盖原 qrels.jsonl**——人工校验后再 mv 定稿。

用法:
    set -a; source .env; set +a
    uv run python -m evals.pool_and_judge --name mydocs-real-v1 --pool-k 12
    # 人工过 evals/datasets/<name>/qrels.candidate.jsonl,确认无误后:
    #   mv qrels.candidate.jsonl qrels.jsonl  并更新 manifest note
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from pydantic import BaseModel, Field

from agent_lg.evals.dataset import load_dataset
from agent_lg.llm.factory import create_chat_model
from agent_lg.rag.search import search
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import close_qdrant_clients

_DATASETS_ROOT = Path("evals/datasets")


class Judgment(BaseModel):
    """LLM 对"某候选文档能否回答某问题"的判定。"""

    relevant: bool = Field(description="这篇文档的内容能否回答/直接支撑该问题")
    grade: int = Field(
        default=1, description="相关程度:2=直接回答问题,1=部分相关/背景支撑,0=不相关"
    )
    reason: str = Field(default="", description="一句话判定理由,供人工复核")


def _pool_candidates(question: str, settings: RagSettings, pool_k: int) -> list[tuple[str, str]]:
    """对一题跑宽召回(hybrid),返回 source 级去重的候选池 [(source, text)]。

    hybrid 开、宽召回:候选池要尽量全(pooling 目标是覆盖所有可能相关文档,漏召回的
    文档无法被判定)。同 source 多 chunk 取首个(判定是文档级)。
    """
    chunks = search(question, top_k=pool_k, settings=settings)
    pool: dict[str, str] = {}
    for c in chunks:
        if c.source not in pool:
            pool[c.source] = c.text
    return list(pool.items())


async def _judge_one(llm, question: str, source: str, text: str) -> Judgment | None:
    """LLM 判定单个候选是否相关。失败返回 None(跳过该候选,不中断整批)。"""
    prompt = (
        "你在为一个 coding agent 的文档检索评测做**相关性判定**。下面是一个用户问题,"
        "以及一篇候选文档的正文节选。请判断:**这篇文档的内容能否回答或直接支撑这个问题?**\n\n"
        "判定标准:\n"
        "- grade=2:文档直接讲了问题所问的那个功能/设计/原因,读它能得到答案。\n"
        "- grade=1:文档部分相关(提到相关概念、是背景/前置,但不是主答案)。\n"
        "- grade=0 且 relevant=false:文档与问题无关(只是词面碰巧相近)。\n\n"
        "严格按内容判定,不要因为文档看起来'像同一个项目'就判相关。\n\n"
        f"问题: {question}\n\n候选文档路径: {source}\n\n正文节选:\n{text[:2500]}"
    )
    try:
        structured = llm.with_structured_output(Judgment)
        return await structured.ainvoke(prompt)
    except Exception as e:  # noqa: BLE001
        print(f"  ⚠️ 判定失败(跳过) {source}: {type(e).__name__}", file=sys.stderr)
        return None


async def _judge_query(
    llm, qid: str, question: str, pool: list[tuple[str, str]], gold: dict[str, int]
) -> list[dict]:
    """对一题的候选池并发判定,合并原 gold(强制保留),返回该题的 qrel 行列表。"""
    results = await asyncio.gather(
        *(_judge_one(llm, question, src, text) for src, text in pool)
    )
    rows: dict[str, int] = {}
    for (src, _text), j in zip(pool, results):
        if j is not None and j.relevant and j.grade >= 1:
            rows[src] = max(rows.get(src, 0), j.grade)
    # 原单答案文档强制保留(已知真值),grade 不低于原值
    for src, g in gold.items():
        rows[src] = max(rows.get(src, 0), g)
    return [
        {"query_id": qid, "source": src, "section": "", "grade": g}
        for src, g in rows.items()
    ]


async def _run(name: str, pool_k: int) -> tuple[list[dict], dict[str, int]]:
    """对数据集每题 pooling+judge,返回(候选 qrel 行, 每题新增候选数统计)。"""
    ds = load_dataset(name, root=_DATASETS_ROOT)
    # hybrid 开的宽召回 settings(读 .env 拿凭证/后端,只覆盖 hybrid 开关)
    settings = RagSettings(hybrid_enabled=True)
    llm = create_chat_model()

    all_rows: list[dict] = []
    added: dict[str, int] = {}
    for q in ds.queries:
        gold = ds.relevant_for(q.query_id)  # {source: grade},原单答案
        pool = _pool_candidates(q.question, settings, pool_k)
        rows = await _judge_query(llm, q.query_id, q.question, pool, gold)
        all_rows.extend(rows)
        added[q.query_id] = len(rows) - len(gold)
        print(
            f"  {q.query_id}: 候选池 {len(pool)} → 判定相关 {len(rows)} "
            f"(原 {len(gold)}, 新增 {added[q.query_id]})"
        )
    return all_rows, added


def main() -> int:
    parser = argparse.ArgumentParser(description="qrels 单答案→多答案黄金集升级(pooling+judge)")
    parser.add_argument("--name", required=True, help="数据集名(evals/datasets/<name>/)")
    parser.add_argument("--pool-k", type=int, default=12, help="每题宽召回候选池大小")
    args = parser.parse_args()

    base = _DATASETS_ROOT / args.name
    if not base.is_dir():
        print(f"数据集不存在: {base}", file=sys.stderr)
        return 1

    print(f"📥 pooling + judge · dataset={args.name} · pool_k={args.pool_k}(hybrid 宽召回)\n")
    try:
        rows, added = asyncio.run(_run(args.name, args.pool_k))
    finally:
        close_qdrant_clients()

    out = base / "qrels.candidate.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total_added = sum(v for v in added.values())
    print(f"\n✅ 候选 qrels 写到: {out}")
    print(f"   共 {len(rows)} 行,{len(added)} 题,新增候选 {total_added} 个(不覆盖原 qrels.jsonl)")
    print("\n⚠️ 人工校验步骤:")
    print(f"   1. 逐题看 {out},剔除误判为相关的文档(LLM 可能过宽)")
    print("   2. 确认无误后: mv qrels.candidate.jsonl qrels.jsonl")
    print('   3. 更新 manifest.json 的 note 为"多答案黄金集,pooling+judge+人工校验"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
