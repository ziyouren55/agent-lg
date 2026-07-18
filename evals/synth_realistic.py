"""真实用户问法评测集合成脚本(非产品码,不进测试/CI)。

与 synth_dataset.py 同源(复用采样/写盘),唯一区别在 prompt:强制 LLM 用
**口语化、换词、模糊**的方式提问,制造"用户问法 ≠ 文档用词"的 gap——
这正是问题重写(query rewriting)要填的 gap。

动机:mydocs-v1 的问题是"对着文档正文提"的,天然带原文术语,query↔文档用词零
距离,导致重写反而帮倒忙(实测规范化/multi-query 均负收益)。本脚本产出的
mydocs-real-v1 模拟真实用户:不懂行、用大白话、换个说法——重写才有发挥空间。

qrels 标注方式与 synth_dataset.py 完全一致(source=采样到的文档),ground truth
同样可靠。变的只是"问题怎么问",不是"答案是哪篇"。

用法:
    set -a; source .env; set +a
    uv run python -m evals.synth_realistic --name mydocs-real-v1 --num 40
"""
from __future__ import annotations

import argparse
import asyncio
import sys

from agent_lg.llm.factory import create_chat_model
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import close_qdrant_clients

# 复用 synth_dataset 的采样/写盘/模型(唯一差异是 prompt)
from evals.synth_dataset import SynthQA, _sample_docs, _write_dataset


async def _synth_one_realistic(llm, source: str, text: str) -> SynthQA | None:
    """对单篇正文合成一条"真实用户口语化"问题。失败返回 None。"""
    prompt = (
        "你在为一个 coding agent 的文档检索系统构造**贴近真实用户**的评测问题。"
        "下面是一篇项目设计文档的正文节选。\n\n"
        "请扮演一个**刚接触这个项目、不熟悉内部术语的开发者**,用他会脱口而出的方式"
        "提一个问题。目标是聚焦文档讲的那个功能/设计点,但**问法要像真实用户**:\n\n"
        "必须做到:\n"
        "- **用大白话/口语**,像随口一问('这个……是咋弄的?'、'为啥要这么搞?')\n"
        "- **避开文档正文里的专有名词和精确术语**——用你自己的、更通俗的说法去指代它们"
        "(比如文档说 'archive JSONL replay',你就说'把之前的对话记录读回来')\n"
        "- 可以**稍微模糊**,不必精确(真实用户往往说不清准确的模块名)\n\n"
        "严格禁止:\n"
        "- 不要照抄文档里的术语/变量名/类名/函数名(这会让问题和文档用词雷同——正是要避免的)\n"
        "- 不要问代码行级/测试细节/'Task N 做什么'\n"
        "- 不要问'这篇文档讲了什么'这种空泛问题\n\n"
        "对比示例(同一个功能):\n"
        "- ❌ 太贴文档:'resume 功能怎么通过 archive JSONL replay 实现跨会话续接?'\n"
        "- ✅ 真实口语:'关掉重开之后,它咋还记得我之前聊了啥?'\n\n"
        "再给出仅基于该正文的参考答案(简洁准确,不编造)。参考答案可以用文档的准确术语"
        "(它是 ground truth,不影响 query 的口语性)。\n\n"
        f"文档路径: {source}\n\n正文节选:\n{text[:3000]}"
    )
    try:
        structured = llm.with_structured_output(SynthQA)
        return await structured.ainvoke(prompt)
    except Exception as e:  # noqa: BLE001
        print(f"  ⚠️ 合成失败(跳过) {source}: {type(e).__name__}", file=sys.stderr)
        return None


async def _synth_all(docs: list[tuple[str, str]]) -> list[tuple[str, SynthQA]]:
    """并发合成所有文档的口语化 QA(保序,过滤失败)。"""
    llm = create_chat_model()
    tasks = [_synth_one_realistic(llm, src, text) for src, text in docs]
    results = await asyncio.gather(*tasks)
    return [(docs[i][0], qa) for i, qa in enumerate(results) if qa is not None]


def main() -> int:
    parser = argparse.ArgumentParser(description="合成真实用户问法 RAG 评测候选")
    parser.add_argument("--name", default="mydocs-real-v1", help="数据集名(输出目录)")
    parser.add_argument("--num", type=int, default=40, help="采样文档数(≈题量)")
    args = parser.parse_args()

    settings = RagSettings()
    print(f"📥 从索引采样 {args.num} 个文档…")
    docs = _sample_docs(settings, args.num)
    print(f"   采到 {len(docs)} 个不同 source")
    if not docs:
        print("索引为空,先 build。")
        return 1

    print(f"🤖 LLM 合成 {len(docs)} 条**口语化**候选 QA(并发)…")
    try:
        pairs = asyncio.run(_synth_all(docs))
    finally:
        close_qdrant_clients()
    print(f"   成功合成 {len(pairs)} 条(失败已跳过)")

    out = _write_dataset(args.name, pairs)
    print(f"\n✅ 真实问法候选数据集写到: {out}")
    print("\n⚠️ 这是 LLM 合成的候选,请人工精修(重点检查:问题是否够口语、是否避开了原文术语)。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
