# RAG rerank 效果基线 —— mydocs-v1 三档对照(2026-07-17)

> 追踪文档。原始逐次记录在 `evals/runs/history.jsonl`(本地 gitignore,可能被清);本文是供后期审查的固化快照。
> 数据集:mydocs-v1(38 题,LLM 合成+人工精修,qrels 每题标 1 个正确文档,match_mode=source)。
> commit:fd546b1(rerank 子系统)+ 后续宽召回修正。top_k=5。

## 一、A 层检索(权威口径,确定性四指标)

三档对照。②③ 的 diff 均相对**前一档**(history 相邻记录),非相对 baseline。

| 指标 | ① baseline(无 rerank) | ② 窄召回 rerank(top_k=5 内重排) | ③ 宽召回 rerank(top_n=20→精排→取5) |
|---|---|---|---|
| recall@1 | 0.4211 | 0.4737 | **0.5000** |
| precision@1 | 0.4211 | 0.4737 | 0.5000 |
| ndcg@1 | 0.4211 | 0.4737 | 0.5000 |
| recall@3 | 0.7105 | 0.7368 | **0.9474** |
| precision@3 | 0.2368 | 0.2456 | 0.3158 |
| ndcg@3 | 0.5934 | 0.6294 | 0.7754 |
| **recall@5** | 0.7368 | 0.7368 | **0.9474** |
| precision@5 | 0.1474 | 0.1474 | 0.1895 |
| **ndcg@5** | 0.6047 | 0.6294 | **0.7754** |
| **mrr** | 0.5592 | 0.5921 | **0.7149** |

**关键结论**:
- **窄召回 rerank 几乎无效**:recall@5 从 0.7368 纹丝不动(=0)。因为 rerank 只重排召回集合、不扩池,排在第 6–20 名的相关文档够不着。只有 recall@1 微涨(把已召回的第 2–5 名提到第 1)。
- **宽召回 rerank 效果爆发**:recall@5 0.7368→0.9474(**+0.21,+28%**)、recall@3 同步 0.9474、nDCG@5 0.6047→0.7754、MRR 0.5592→0.7149。向量召回 top-20 里其实藏着 95% 的正确答案,只是排在 6–20 名被窄窗切掉;宽召回+精排把它们提进前 5。
- **根因判定**:早期"rerank 提升不大"的原因是 top_k=5 窄召回锁死了 rerank 的候选池,不是语料差。语料召回能力其实很好(top-20 覆盖 95%)。

## 二、recall@1 未随之飙升的分析(留待后续)

- recall@3 = recall@5 = 0.9474 但 recall@1 只有 0.50 → 中间差 0.45:这些题的正确文档被 rerank 提进了前 3,但没排到第 1。
- 说明召回问题已基本解决(top-20 覆盖 95% 且已提进前 3),剩下是"精排头部"问题:listwise LLM 能分辨相关/不相关(进前 3),但"多篇都相关时谁最相关"的细粒度区分还不够强。
- 疑因:listwise 头部区分固有模糊 / 合成集每题只标 1 个正确文档(rerank 排第 1 的那篇可能客观也很相关,只是非标注那篇 → recall@1 被"冤枉")。
- **待办诊断**(未做):读 per-query detail,挑"正确文档排第 2/3"的题,看 rerank 排第 1 的文档主题是否也高度相关——若相关则是评测集单标注的锅,非 rerank 弱。

## 三、B 层 ragas(语义参考口径,rerank on 窄召回那次)

| 指标 | off | on(窄召回) | 变化 | 备注 |
|---|---|---|---|---|
| context_precision | 0.5870 | 0.7056 | ⬆ +0.1186 | 与 A 层排序质量提升一致,B 层独立佐证 |
| faithfulness | 0.8055 | 0.8222 | ⬆ +0.0167 | |
| answer_correctness | 0.4752 | 0.4851 | ⬆ +0.0099 | |
| context_recall | 0.6360 | 0.6294 | ⬇ -0.0066 | 噪声级;**A 层权威 recall 为准**(spec 口径) |
| answer_relevancy | 0.7256 | 0.6876 | ⬇ -0.0380 | 唯一明显降;ragas 该指标方差大,多跑几次仍降再查 |

注:这是**窄召回** rerank 的 ragas。宽召回修正后未重跑 ragas(ragas 慢,A 层权威已足够说明问题)。宽召回下 B 层 context_precision/recall 预期更高,留后续验证。

## 四、耗时(并行化 + rerank 代价)

| 跑法 | 耗时 | 说明 |
|---|---|---|
| A 层 baseline(无 rerank) | 秒级 | 纯向量召回 |
| A 层 窄召回 rerank | 2:07 | 每题一次 listwise LLM 调用(5 条) |
| A 层 宽召回 rerank | 2:31 | 每题一次 listwise LLM 调用(20 条,prompt 更长) |
| B 层 ragas(并行化后,rerank on) | 9:38 | vs 上轮串行基线 ~11min;judge 阶段 RunConfig(max_workers=8) 并发生效(进度条可见)。本次混入 rerank 开销,纯并行化提速需 rerank off 单独对照 |

**决策印证**:rerank 让 A 层从秒级变 2+ 分钟 → **默认关**(RAG_RERANK_ENABLED=false)的决策正确。主 agent 高频 doc_search 不背此延迟;评测/高价值检索显式开。

## 五、复现命令

```bash
set -a; source .env; set +a
# ① baseline
RAG_RERANK_ENABLED=false uv run python -m agent_lg.evals retrieval --dataset mydocs-v1
# ② 窄召回 rerank(rerank_top_n 不设或 ≤ top_k)
RAG_RERANK_ENABLED=true uv run python -m agent_lg.evals retrieval --dataset mydocs-v1
# ③ 宽召回 rerank(关键正确姿势)
RAG_RERANK_ENABLED=true RAG_RERANK_TOP_N=20 uv run python -m agent_lg.evals retrieval --dataset mydocs-v1
# B 层 ragas(并行化)
E2E=true RAG_RERANK_ENABLED=true uv run python -m agent_lg.evals ragas --dataset mydocs-v1
```
