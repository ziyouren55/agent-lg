#!/usr/bin/env bash
# DuRetrieval 评测 sweep —— 一次跑完所有对照档,后台可挂。
#
# 前置(已完成):evals/load_duretrieval.py 已 build 好 duretrieval 独立索引
#   (RAG_QDRANT_COLLECTION=duretrieval,5000 篇子库,300 query)。
#
# 注意:跑 hybrid 档(⑥⑦)前,需先用 RAG_HYBRID_ENABLED=true 重 build 带 sparse 的索引。
#
# 用法:
#   cd <项目根>
#   nohup bash evals/run_duretrieval_sweep.sh > evals/runs/duretrieval-sweep.log 2>&1 &
#   # 跑完把 evals/runs/duretrieval-sweep.log 或 evals/runs/history.jsonl 给 Claude 解读
#
# 口径提醒(重要):
#   DuRetrieval 多数 query 有多个正确文档(qid→多 pid),所以 recall 天生偏低
#   (分母是多文档),不能直接和 mydocs(每题 1 正确文档)比大小。
#   跨数据集看**同集内 baseline→各手段的相对提升**,以及 MRR/nDCG(对多答案更稳健)。
#
# 每档结果自动 append 到 evals/runs/history.jsonl(layer=retrieval, dataset=duretrieval),
# 相邻档之间 CLI 会打印 diff 箭头。全部跑完后 history.jsonl 里按顺序就是各档。

set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

# 载入凭证 + 指向独立索引(关键:别污染 mydocs)
set -a; source .env; set +a
export RAG_QDRANT_COLLECTION=duretrieval

DS=duretrieval
run() {
  local label="$1"; shift
  echo ""
  echo "════════════════════════════════════════════════════"
  echo "▶ $label  ($(date '+%H:%M:%S'))"
  echo "  env: $*"
  echo "════════════════════════════════════════════════════"
  # shellcheck disable=SC2086
  env "$@" uv run python -m agent_lg.evals retrieval --dataset "$DS" 2>&1 \
    | grep -vE "meta_path|shutting down|qdrant_client|UserWarning|create_payload_index"
}

echo "DuRetrieval sweep 开始 $(date)"
echo "数据集: $DS  |  collection: $RAG_QDRANT_COLLECTION"

# ① baseline:无重写、无 rerank
run "① baseline(纯向量)" \
    RAG_QUERY_REWRITE_ENABLED=false RAG_RERANK_ENABLED=false

# ② rerank 宽召回(top_n=20),无重写 —— 单独看 rerank 贡献
run "② rerank 宽召回(top_n=20)" \
    RAG_QUERY_REWRITE_ENABLED=false RAG_RERANK_ENABLED=true RAG_RERANK_TOP_N=20

# ③ 规范化改写,无 rerank —— 单独看规范化重写贡献
run "③ 规范化改写(normalize)" \
    RAG_QUERY_REWRITE_ENABLED=true RAG_REWRITE_STRATEGY=normalize RAG_RERANK_ENABLED=false

# ④ multi-query 改写,无 rerank —— 单独看 multi-query 贡献
run "④ multi-query 改写" \
    RAG_QUERY_REWRITE_ENABLED=true RAG_REWRITE_STRATEGY=multi_query RAG_RERANK_ENABLED=false

# ⑤ 组合:multi-query + rerank —— 看两者叠加
run "⑤ multi-query + rerank(top_n=20)" \
    RAG_QUERY_REWRITE_ENABLED=true RAG_REWRITE_STRATEGY=multi_query \
    RAG_RERANK_ENABLED=true RAG_RERANK_TOP_N=20

# ⑥ hybrid(向量+BM25),无 rerank —— 单独看 hybrid 召回贡献
run "⑥ hybrid(向量+BM25)" \
    RAG_QUERY_REWRITE_ENABLED=false RAG_RERANK_ENABLED=false RAG_HYBRID_ENABLED=true

# ⑦ hybrid + rerank —— hybrid 宽候选喂 rerank(注:需先做 rerank timeout 加固,
#    否则 LLMReranker 无超时可能 hang,见 todo.md:14)
run "⑦ hybrid + rerank(top_n=20)" \
    RAG_QUERY_REWRITE_ENABLED=false RAG_HYBRID_ENABLED=true \
    RAG_RERANK_ENABLED=true RAG_RERANK_TOP_N=20

echo ""
echo "════════════════════════════════════════════════════"
echo "✅ 全部跑完 $(date)"
echo "结果已 append 到 evals/runs/history.jsonl(dataset=duretrieval 的 7 条)。"
echo "把本 log 或 history.jsonl 给 Claude 解读。"
echo "════════════════════════════════════════════════════"
