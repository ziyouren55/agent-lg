# RAG Hybrid 检索效果验证 —— 七策略 × 三数据集完整对照(2026-07-27)

> 追踪文档。原始逐次记录在 `evals/runs/history.jsonl`(本地 gitignore),每条带 `strategy`
> 字段可辨识策略档。本文是供后期审查的固化结论。
> 关联:rerank 见 `docs/rag-rerank-eval-baseline-2026-07-17.md`;query-rewrite 见
> `docs/rag-query-rewrite-eval-2026-07-18.md`(结尾预告的"下一步 hybrid"即本文)。

## 结论速览

1. **`hybrid+rerank` 是最强组合**——两个 md 集都拿到全场最高 recall@5(v1 0.882、real 0.668),
   且相对"rerank 单独"仍有正增益。**BM25 补召回与 rerank 精排是正交叠加**,不是二选一。
2. **hybrid 的价值必须靠 rerank 收口才能兑现**。口语问法(real-v1)下,**纯 hybrid 反而负收益**
   (-0.027)——BM25 单独引入词面噪声拉低 recall;但配 rerank 把噪声滤掉后,BM25 补的真相关
   文档凸显,hybrid+rerank 反超所有单一手段。这是本轮最反直觉、也最关键的发现。
3. **rerank 仍是单点最强增强**,与前两轮结论一致;hybrid 是"锦上添花且依赖 rerank"的第二层。
4. **问题重写(normalize/multi-query)延续边际/负收益**,三轮评测一致,默认关是对的。

## 重要:本轮口径变化(不可与旧报告直接比大小)

**qrels 已从单答案升级为多答案黄金集**(pooling + LLM relevance judgment + g2-only 收口):
- 旧报告(rerank/rewrite 两篇)的 mydocs 是**单答案 qrels**(每题 1 个正确文档),会把"检索到
  另一篇同样相关的文档"误判为未命中——对 hybrid/rerank 不公平。
- 本轮对每题跑宽召回(hybrid,pool_k=12~15)建候选池,LLM 判定每个候选相关性,只收 g2(直接
  回答)+ 原单答案保底,人工统一收口。均相关文档/题:v1 2.47、real 3.82、mixed 1.44。
- **后果:baseline recall 绝对值与旧报告不可比**(分母变大)。旧 real-v1 baseline recall@5=0.40
  是单答案口径;本轮 0.554 是多答案口径。**只看本轮同集内 baseline→各手段的相对 delta**,
  以及 MRR/nDCG(对多答案稳健)。

## 三个数据集

| 数据集 | 题数 | 问法 | 均相关/题 | 特点 |
|---|---|---|---|---|
| mydocs-v1 | 38 | 贴合文档(带原文术语) | 2.47 | query↔文档用词近,baseline 天然高 |
| mydocs-real-v1 | 60 | 口语化(避开术语) | 3.82 | **真实用户问法**,最能体现召回难度 |
| mydocs-mixed-v1 | 16 | 口语化 | 1.44 | pdf/docx 多文档类型,小集区分度低 |

## 完整对照表(recall@1 / recall@5 / MRR / nDCG@5,Δ 为 vs baseline 的 recall@5)

### mydocs-v1(贴合问法,38 题)

| 策略 | recall@1 | recall@5 | MRR | nDCG@5 | Δrecall@5 |
|---|---|---|---|---|---|
| baseline(纯dense) | 0.458 | 0.728 | 0.877 | 0.751 | — |
| +rerank | 0.466 | 0.822 | 0.934 | 0.842 | +0.094 |
| +规范化改写 | 0.456 | 0.716 | 0.846 | 0.727 | **-0.012** |
| +multi-query | 0.454 | 0.771 | 0.896 | 0.773 | +0.042 |
| multi-query+rerank | 0.466 | 0.802 | 0.934 | 0.828 | +0.073 |
| +hybrid | 0.449 | 0.768 | 0.897 | 0.777 | +0.040 |
| **hybrid+rerank** | **0.506** | **0.882** | **0.987** | **0.905** | **+0.154** |

### mydocs-real-v1(口语问法,60 题 —— 主靶)

| 策略 | recall@1 | recall@5 | MRR | nDCG@5 | Δrecall@5 |
|---|---|---|---|---|---|
| baseline(纯dense) | 0.197 | 0.554 | 0.733 | 0.587 | — |
| +rerank | 0.360 | 0.618 | 0.964 | 0.724 | +0.065 |
| +规范化改写 | 0.207 | 0.506 | 0.717 | 0.548 | **-0.048** |
| +multi-query | 0.194 | 0.545 | 0.736 | 0.577 | **-0.009** |
| multi-query+rerank | 0.356 | 0.626 | 0.956 | 0.727 | +0.072 |
| +hybrid | 0.252 | 0.526 | 0.759 | 0.580 | **-0.027** |
| **hybrid+rerank** | **0.369** | **0.668** | 0.958 | **0.777** | **+0.115** |

### mydocs-mixed-v1(pdf/docx 多类型,16 题小集)

| 策略 | recall@1 | recall@5 | MRR | nDCG@5 | Δrecall@5 |
|---|---|---|---|---|---|
| baseline(纯dense) | 0.677 | 0.792 | 0.906 | 0.799 | — |
| +rerank | 0.740 | 0.979 | 0.969 | 0.957 | +0.187 |
| +规范化改写 | 0.708 | 0.854 | 0.906 | 0.860 | +0.062 |
| +multi-query | 0.708 | 0.823 | 0.906 | 0.827 | +0.031 |
| +hybrid | 0.677 | 0.771 | 0.896 | 0.767 | **-0.021** |
| rerank / mq+rerank / hybrid+rerank | 0.740 | 0.979 | 0.969 | 0.957 | +0.187 |

> mixed 集三个含 rerank 的档数值完全相同(0.979):16 题小集 + 候选池小(pooling 时多为 1~2 个
> 相关文档),rerank 一开就把相关文档全顶到前排,殊途同归。小集区分度低,仅作趋势参考。

## 关键洞察

### 1. hybrid 单独负收益、hybrid+rerank 最强 —— 噪声与收口的博弈
real-v1 口语问法下,**纯 hybrid recall@5=0.526 < baseline 0.554(-0.027)**,但
**hybrid+rerank=0.668 > rerank 单独 0.618(+0.050)**。机理:
- BM25 靠词面匹配,口语问法(用户用大白话、避开术语)与文档词面对不齐,BM25 腿捞回的候选
  里混入词面碰巧相近的**噪声文档**,平权进 RRF 融合后把真相关文档挤出 top-5 → 拉低 recall。
- 但 BM25 也捞回了 dense 漏掉的**真词面相关**文档(dense 语义漂移错过的)。这些文档单看融合
  排名不高,**一旦 rerank 用"与问题的相关性"重新判定,就被顶上来**——噪声被 rerank 滤掉,
  真相关被 rerank 救回。
- 结论:**hybrid 不该单独上,要么不用、要么必须配 rerank**。BM25 提供"更全的候选池",
  rerank 提供"从池里挑对的"——两者是流水线关系,不是替代关系。

### 2. rerank 对口语问法的 recall@1 翻倍效应(延续前两轮)
real-v1: baseline recall@1=0.197 → rerank 0.360(+83%) → hybrid+rerank 0.369。MRR 从 0.733
飙到 0.96。rerank 是"带着候选判断与用户真实意图的相关性",不依赖 query 用词对不对,所以
口语问法下增益最大。这与 rerank/rewrite 两轮报告完全一致。

### 3. 问题重写三轮一致的边际/负收益
normalize 在 v1/real 两个集**都是负收益**(-0.012 / -0.048);multi-query 微正到微负。
三轮评测(rerank/rewrite/hybrid)一致证明:LLM 盲改 query(不知文档词表)不如 rerank(看着
候选判断)。默认关(RAG_QUERY_REWRITE_ENABLED=false)是数据支持的正确默认。

### 4. 贴合问法(v1) vs 口语问法(real)的 baseline 落差
v1 baseline recall@5=0.728,real 仅 0.554——同一批文档、同样多答案口径,口语问法 baseline
低 0.17。印证"合成集问法贴合文档"的乐观偏差:real-v1 才是真实用户面前的召回水平,也是
各增强手段(尤其 hybrid+rerank +0.115)最该发力的场景。

## 决策

- **hybrid 作为可插拔基础设施合并,默认关**(RAG_HYBRID_ENABLED=false)。数据表明:hybrid
  单独可能负收益,只在配 rerank 时兑现价值——不该让主链路默认背 BM25 索引开销 + 单独负收益。
- **高价值检索场景推荐 `hybrid+rerank` 组合**:两个 md 集都是全场最强,BM25 补召回 + rerank
  收口正交叠加。评测/关键检索显式开双档。
- **rerank 仍是首选单点增强**(默认关,场景开),口语问法下 recall@1 翻倍。
- **问题重写维持默认关**,三轮负结果一致。

## 工程改动(支撑本轮评测)

1. **rerank timeout 根因修复**(`src/agent_lg/rag/rerank/llm.py`):同步 `structured.invoke`
   无超时,批量评测单次网关 hang 会卡死整流程(前作 duretrieval sweep 首跑即卡死)。用单线程
   `ThreadPoolExecutor + future.result(timeout)` 加墙钟硬上界(`RAG_RERANK_TIMEOUT_SEC` 默认
   30s),超时退回向量原序(复用既有降级契约)。本轮 sweep 全程无 hang。
2. **strategy 辨识字段**(`src/agent_lg/evals/report.py`):HistoryEntry 加 `strategy`,
   `last_entry` 匹配键扩到 `(layer,dataset,strategy)`——21 档交错跑时 render_diff 基线取
   同策略上一次而非任意上一条。
3. **题级并发**(`src/agent_lg/evals/retrieval.py`):`run_retrieval` 加 `concurrency` 线程池
   并发,主线程预热 qdrant client 缓存(避免多线程抢 embedded 文件锁)。**60 题 hybrid 档从
   串行 ~480s 降到 ~13s(~35×)**,21 档全 sweep 从预估 1~2h 降到 ~9min。
4. **数据集升级脚本**(`evals/pool_and_judge.py`):pooling + LLM judge 产多答案候选 qrels。
5. **sweep 脚本**(`evals/run_mydocs_sweep.sh`):三集 × 7 档,collection=docs,hybrid 档前
   校验 sparse config,每档带 --strategy + --concurrency。

## 待办 / 局限

- **mydocs-real-v1 多答案 judge 偏宽**:g2-only 收口后仍有个别空泛问题(如"加了哪几类测试")
  被标多个相关文档。空泛问题本身该在数据集层剔除,本轮为对齐"直接采纳"未逐题精修。
- **mixed-v1 小集(16 题)区分度低**:含 rerank 三档数值相同,仅作趋势参考。
- duretrieval(业界标准集)sweep 仍待重跑——现在 rerank 有超时保护 + 并发,可低成本补上。
