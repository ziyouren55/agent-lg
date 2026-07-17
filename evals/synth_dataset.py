"""一次性评测集合成脚本(非产品代码,不进测试/CI)。

从当前 RAG 索引采样 N 个文档 → 每个文档取代表性正文喂 LLM →
产出候选 {question, reference_answer} + qrels(source=该文档) →
写到 evals/datasets/<name>/,供人工精修。

设计取舍:
- 命中标注按 source(与评测框架 match_mode="source" 一致),qrels 的 source 直接
  填采样到的文档路径 —— 该问题就是"读这篇文档提的",天然命中该 source。
- 每个 source 取正文最长的一个 chunk 作代表(信息量大,LLM 更能提出有意义的问题)。
- reference_answer 让 LLM 基于该正文作答(供 B 层 ragas answer_correctness/context_recall)。
- 合成产物是候选,质量由人工精修保证(合成 ground truth 不盲信)。

用法:
    set -a; source .env; set +a
    uv run python -m evals.synth_dataset --name mydocs-v1 --num 40
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from pydantic import BaseModel, Field

from agent_lg.llm.factory import create_chat_model
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import _get_qdrant_client, close_qdrant_clients


class SynthQA(BaseModel):
    """LLM 合成的一条候选问答。"""

    question: str = Field(description="一个用户可能对这篇文档提出的、具体而自然的问题")
    reference_answer: str = Field(description="仅基于给定正文的参考答案，简洁准确，不编造")


def _code_density(text: str) -> float:
    """粗估 chunk 的"代码/施工密度"：代码/步骤符号占比越高越可能是代码块。

    plans/specs 里最长的 chunk 往往是贴的测试代码或 Task/Step 步骤，对它们提问会得到
    过拟合的"某测试里 xxx 值是什么"问题。用密度打分把这类 chunk 排到后面，优先选概述段。
    """
    if not text:
        return 1.0
    markers = ("```", "- [ ]", "- [x]", "Run:", "def ", "assert ", "import ",
               "Step ", "Task ", "Create ", "Modify ", "```python")
    hits = sum(text.count(m) for m in markers)
    return hits / max(len(text) / 200, 1)  # 每 ~200 字符里的标记数


def _overview_score(text: str) -> float:
    """"概述型"打分：越高越像设计意图/概述段（低代码密度 + 适中长度）。

    偏好 300~1500 字的散文段落（够表达一个设计点，又不是超长代码块）。
    """
    n = len(text)
    if n < 150:
        return 0.0  # 太短，信息不足
    length_fit = 1.0 if 300 <= n <= 1500 else (0.5 if n <= 3000 else 0.2)
    return length_fit / (1.0 + _code_density(text))


def _sample_docs(settings: RagSettings, num: int) -> list[tuple[str, str]]:
    """从 qdrant 采样 num 个不同 source，每个取"最概述型"的 chunk（非最长）。

    返回 [(source, text)]。选概述段而非最长 chunk，是为了让 LLM 对着设计意图/概述提问，
    而不是对着测试代码块提问（后者产出过拟合的代码行级问题，见 _overview_score）。
    """
    client = _get_qdrant_client(str(settings.qdrant_path))
    coll = settings.qdrant_collection
    best: dict[str, tuple[float, str]] = {}  # source -> (概述分, 正文)
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=coll, limit=500, with_payload=True, with_vectors=False,
            offset=offset,
        )
        for p in points:
            src = str(p.payload.get("source", ""))
            text = str(p.payload.get("text", ""))
            if not src or not text:
                continue
            score = _overview_score(text)
            if src not in best or score > best[src][0]:
                best[src] = (score, text)
        if offset is None:
            break
    # 只保留有概述段的 source（概述分 > 0），按概述分降序取前 num 个
    ranked = sorted(
        ((src, txt) for src, (sc, txt) in best.items() if sc > 0),
        key=lambda kv: best[kv[0]][0],
        reverse=True,
    )
    return ranked[:num]


async def _synth_one(llm, source: str, text: str) -> SynthQA | None:
    """对单篇文档正文合成一条 QA。失败返回 None（跳过，不中断整批）。"""
    prompt = (
        "你在为一个 **coding agent 的文档检索系统**构造评测问题。这个 agent 会检索项目的"
        "设计文档(plans/specs)来理解某个功能怎么设计、为什么这么做。下面是一篇文档的正文节选。\n\n"
        "请站在**使用这个 agent 的开发者**角度，提出一个他真会问的问题——聚焦"
        "**设计意图 / 架构决策 / 某功能是怎么实现的 / 为什么选这个方案**这个层面。\n\n"
        "严格禁止:\n"
        "- 不要问代码行级细节(如'某变量的值是什么'、'某函数第几行做什么')\n"
        "- 不要问测试细节(如'某测试断言什么'、'某 fake 类怎么写')\n"
        "- 不要问'Task N/Step N 做什么'这种施工步骤\n"
        "- 不要问'这篇文档讲了什么'这种空泛问题\n\n"
        "好问题示例:'resume 功能是怎么做到跨会话续接的?'、'为什么取消机制选择 interrupt 而非直接杀线程?'、"
        "'MCP 集成的分层设计是怎样的?'\n\n"
        "再给出仅基于该正文的参考答案(简洁准确，不编造正文里没有的内容)。\n\n"
        f"文档路径: {source}\n\n正文节选:\n{text[:3000]}"
    )
    try:
        structured = llm.with_structured_output(SynthQA)
        return await structured.ainvoke(prompt)
    except Exception as e:  # noqa: BLE001
        print(f"  ⚠️ 合成失败(跳过) {source}: {type(e).__name__}", file=sys.stderr)
        return None


async def _synth_all(docs: list[tuple[str, str]]) -> list[tuple[str, SynthQA]]:
    """并发合成所有文档的 QA（保序，过滤失败）。"""
    llm = create_chat_model()
    tasks = [_synth_one(llm, src, text) for src, text in docs]
    results = await asyncio.gather(*tasks)
    return [(docs[i][0], qa) for i, qa in enumerate(results) if qa is not None]


def _write_dataset(name: str, pairs: list[tuple[str, SynthQA]]) -> Path:
    """写候选数据集到 evals/datasets/<name>/。"""
    out = Path("evals/datasets") / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "name": name,
                "match_mode": "source",
                "note": "LLM 合成候选，待人工精修。source=采样到的文档路径。",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    with (out / "queries.jsonl").open("w", encoding="utf-8") as fq, (
        out / "qrels.jsonl"
    ).open("w", encoding="utf-8") as fr:
        for i, (source, qa) in enumerate(pairs, 1):
            qid = f"q{i:03d}"
            fq.write(
                json.dumps(
                    {"query_id": qid, "question": qa.question,
                     "reference_answer": qa.reference_answer},
                    ensure_ascii=False,
                )
                + "\n"
            )
            fr.write(
                json.dumps(
                    {"query_id": qid, "source": source, "section": "", "grade": 1},
                    ensure_ascii=False,
                )
                + "\n"
            )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="合成 RAG 评测候选数据集")
    parser.add_argument("--name", default="mydocs-v1", help="数据集名（输出目录）")
    parser.add_argument("--num", type=int, default=40, help="采样文档数（≈题量）")
    args = parser.parse_args()

    settings = RagSettings()
    print(f"📥 从索引采样 {args.num} 个文档…")
    docs = _sample_docs(settings, args.num)
    print(f"   采到 {len(docs)} 个不同 source")
    if not docs:
        print("索引为空，先 build。")
        return 1

    print(f"🤖 LLM 合成 {len(docs)} 条候选 QA(并发)…")
    try:
        pairs = asyncio.run(_synth_all(docs))
    finally:
        close_qdrant_clients()
    print(f"   成功合成 {len(pairs)} 条(失败已跳过)")

    out = _write_dataset(args.name, pairs)
    print(f"\n✅ 候选数据集写到: {out}")
    print(f"   queries.jsonl / qrels.jsonl / manifest.json 各 {len(pairs)} 条")
    print("\n⚠️ 这是 LLM 合成的候选，请人工精修：")
    print("   1. 删掉太空泛/太蠢的问题")
    print("   2. 修正 reference_answer 里的错误")
    print("   3. 确认 qrels 的 source 标对(该问题真该命中这篇文档)")
    print(f"   4. 精修后跑: uv run python -m agent_lg.evals retrieval --dataset {args.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
