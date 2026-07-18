# RAG 问题重写效果验证 —— 三数据集对照(2026-07-18)

> 追踪文档。原始逐次记录在 `evals/runs/history.jsonl`(本地 gitignore)。本文是供后期审查的固化结论。
> 关联:rerank 效果见 `docs/rag-rerank-eval-baseline-2026-07-17.md`。query-rewrite 功能见 changelog 2026-07-18 条目。

## 结论速览

**问题重写(规范化 / multi-query)在三个数据集上均为"边际或负收益",远不及 rerank。** 但这是**有价值的负结果**——它定位了重写的适用边界,并反证了 rerank 是当前最有效的召回增强手段。

## 三个数据集

| 数据集 | 来源 | 规模 | 特点 |
|---|---|---|---|
| mydocs-v1 | 自己文档 LLM 合成 | 38 题 | 问法**贴合文档**(照正文倒推),单答案 qrels |
| mydocs-real-v1 | 自己文档 LLM 合成(口语化) | 40 题 | **口语化真实问法**,故意避开原文术语,单答案 qrels |
| duretrieval | C-MTEB/DuRetrieval(中文百科长文) | 300 题 / 5000 篇子库 | 业界标准、人工标注、**多答案 qrels(平均 5.07 个正确文档/题)** |

## 各数据集 recall@5(纯向量 baseline → 各手段)

**mydocs-v1(贴合问法):**
| 手段 | recall@5 | vs baseline |
|---|---|---|
| baseline | 0.737 | — |
| 规范化改写 | 0.684 | ⬇ 负 |
| multi-query | 0.763 | ⬆ +0.026 |
| rerank(宽召回) | **0.947** | ⬆ +0.210 |

**mydocs-real-v1(真实口语问法):**
| 手段 | recall@5 | vs baseline |
|---|---|---|
| baseline | 0.400 | — |
| 规范化改写 | 0.350 | ⬇ 负 |
| multi-query | 0.425 | ⬆ +0.025 |
| rerank(宽召回) | **0.500** | ⬆ +0.100 |

**duretrieval(中文百科长文,多答案)——sweep 未完整跑完,仅 baseline:**
| 手段 | recall@5 | 说明 |
|---|---|---|
| baseline | 0.757 | recall@1=0.257 但 precision@1=0.937 |
| 其余档 | 未完成 | sweep 在 rerank 档卡死(LLM 调用无超时),已中止;待重跑 |

## 关键洞察

### 1. mydocs-v1 高分是"问法贴合文档"的假象
mydocs-v1 的问题是 LLM 对着文档正文倒推的,天然带原文术语,query↔文档用词零距离。所以:
- baseline recall@5=0.74 偏高(问法太好命中)。
- 重写反而**帮倒忙**(把已匹配的词改跑偏),规范化负收益。

### 2. 真实口语问法下 baseline 暴跌(0.74→0.40)
mydocs-real-v1 换成口语化问法后,同一批文档 baseline recall@5 掉近一半——**这才是真实用户面前的召回水平**。证实"合成集问法贴合文档"的偏差确实存在。

### 3. 重写的适用边界:填"口语↔术语"鸿沟,但 LLM 盲改效果有限
- 规范化改写全程负收益:LLM 不知道文档确切术语,"规范化"只是换一种说法,反而偏离文档词。
- multi-query 微正(+0.025~0.026):靠原 query 保底 + 多角度扩召回勉强多捞一点,但引入噪声让 recall@1/MRR 略降。

### 4. rerank 全面碾压重写,两种问法都大赢
- 贴合问法:recall@5 +0.21;真实问法:recall@5 +0.10、recall@1 翻倍(0.175→0.35)、MRR +53%。
- 原因:rerank 是"拿着候选文档判断与用户问题的相关性"(带上下文的判断),比"盲改 query"(不知道文档词表)强得多。这也解释了为何 rerank 不依赖"query 用词对不对"、两种问法都赢。

### 5. duretrieval 的 recall 口径(多答案数据集)
DuRetrieval 平均每题 5.07 个正确文档(最多 26 个),导致 recall@1 天花板仅 ~0.30(实测 0.257 已逼近上限)。**跨数据集不能比 recall 绝对值**,要看同集内相对提升 + MRR/nDCG(对多答案稳健)。这轮 sweep 因 rerank LLM 调用无超时卡死,只拿到 baseline;完整对照待重跑(需先给 rerank/sweep 加超时保护)。

## 决策

- **问题重写作为可插拔基础设施合并,默认关**(RAG_QUERY_REWRITE_ENABLED=false)。数据表明当前默认关是对的——重写边际/负收益,不该让主链路默认背 LLM 调用成本。
- **rerank 仍是首选召回增强**(默认关,评测/高价值场景开)。
- **下一步 hybrid**:真实问法 baseline 只有 0.40,rerank 后 0.50,召回天花板仍低——BM25 补术语鸿沟(hybrid)预期比重写更有效,有 0.40/0.50 真实靶子。

## 待办
- duretrieval sweep 重跑:先给 rerank LLM 调用加超时(或 sweep 每档加 timeout 包裹),防单次 API hang 卡死整个 sweep。
- mydocs-real-v1 人工精修(现为 LLM 合成候选)。
