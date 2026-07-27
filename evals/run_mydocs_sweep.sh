#!/usr/bin/env bash
# mydocs 三数据集检索评测 sweep —— 一次跑完 7 档策略对照,后台可挂。
#
# 前置:
#   - 索引 collection=docs 已 build,且带 sparse config(hybrid 档需要)。
#     脚本开头会校验 sparse config 存在,缺则响亮报错退出(不静默跑错)。
#   - rerank 已加超时保护(RAG_RERANK_TIMEOUT_SEC,默认 30s),②⑤⑦ 档不会 hang 卡死。
#
# 用法:
#   cd <项目根>
#   nohup bash evals/run_mydocs_sweep.sh > evals/runs/mydocs-sweep.log 2>&1 &
#   # 跑完把 evals/runs/mydocs-sweep.log 或 history.jsonl 给 Claude 解读
#
# 口径提醒(重要):
#   qrels 已升级为多答案黄金集(pooling+judge, g2-only 收口),每题多个正确文档,
#   recall 分母是多文档。跨数据集不能直接比 recall 绝对值;看**同集内 baseline→各手段
#   的相对提升**,以及 MRR/nDCG(对多答案稳健)。history.jsonl 每条带 strategy 字段,
#   render_diff 按 (layer,dataset,strategy) 找同策略上一次做基线。
#
# 每档结果自动 append 到 evals/runs/history.jsonl(layer=retrieval,带 strategy)。

set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

# 载入凭证 + 指向 mydocs 索引(collection=docs,默认值,显式声明防污染)
set -a; source .env; set +a
export RAG_QDRANT_COLLECTION=docs

# 题级并发度(线程池)。检索是同步 IO(embed/qdrant/LLM),并发大幅提速评测。
# embedded qdrant 并发只读安全(run_retrieval 主线程预热共享 client)。可按网关承受力调。
CONCURRENCY="${SWEEP_CONCURRENCY:-8}"

DATASETS=("mydocs-v1" "mydocs-real-v1" "mydocs-mixed-v1")

# ── 前置校验:collection=docs 必须带 sparse config(否则 hybrid 档静默跑成纯 dense) ──
echo "🔍 校验 collection=docs 的 sparse config…"
uv run python - <<'PY'
import sys
from agent_lg.rag.settings import RagSettings
from qdrant_client import QdrantClient
s = RagSettings()
c = QdrantClient(path=str(s.qdrant_path))
try:
    info = c.get_collection(s.qdrant_collection)
    sparse = info.config.params.sparse_vectors
    if not sparse:
        print(f"❌ collection={s.qdrant_collection} 无 sparse config → hybrid 档会跑成纯 dense。", file=sys.stderr)
        print("   需用 RAG_HYBRID_ENABLED=true 重 build 带 sparse 的索引。", file=sys.stderr)
        sys.exit(1)
    print(f"✅ collection={s.qdrant_collection} sparse config OK: {list(sparse.keys())} ({info.points_count} pts)")
finally:
    c.close()
PY

run() {
  local dataset="$1"; local strategy="$2"; shift 2
  echo ""
  echo "──────────────────────────────────────────────"
  echo "▶ [$dataset] $strategy  ($(date '+%H:%M:%S'))"
  echo "  env: $*"
  echo "──────────────────────────────────────────────"
  # shellcheck disable=SC2086
  env "$@" uv run python -m agent_lg.evals retrieval --dataset "$dataset" --strategy "$strategy" --concurrency "$CONCURRENCY" 2>&1 \
    | grep -vE "meta_path|shutting down|qdrant_client|UserWarning|create_payload_index|jieba|Loading model|Prefix dict|Building prefix"
}

echo ""
echo "════════════════════════════════════════════════════"
echo "mydocs sweep 开始 $(date)  |  collection: $RAG_QDRANT_COLLECTION"
echo "数据集: ${DATASETS[*]}  ×  7 档策略"
echo "════════════════════════════════════════════════════"

for DS in "${DATASETS[@]}"; do
  echo ""
  echo "████████████████████████████████████████████████████"
  echo "█  数据集: $DS"
  echo "████████████████████████████████████████████████████"

  # ① baseline:纯向量,无重写、无 rerank、无 hybrid
  run "$DS" baseline \
      RAG_QUERY_REWRITE_ENABLED=false RAG_RERANK_ENABLED=false RAG_HYBRID_ENABLED=false

  # ② rerank 宽召回(top_n=20) —— 单独看 rerank 贡献
  run "$DS" rerank \
      RAG_QUERY_REWRITE_ENABLED=false RAG_RERANK_ENABLED=true RAG_RERANK_TOP_N=20 RAG_HYBRID_ENABLED=false

  # ③ 规范化改写 —— 单独看 normalize 贡献
  run "$DS" normalize \
      RAG_QUERY_REWRITE_ENABLED=true RAG_REWRITE_STRATEGY=normalize RAG_RERANK_ENABLED=false RAG_HYBRID_ENABLED=false

  # ④ multi-query 改写 —— 单独看 multi-query 贡献
  run "$DS" multi_query \
      RAG_QUERY_REWRITE_ENABLED=true RAG_REWRITE_STRATEGY=multi_query RAG_RERANK_ENABLED=false RAG_HYBRID_ENABLED=false

  # ⑤ multi-query + rerank —— 两者叠加
  run "$DS" multi_query_rerank \
      RAG_QUERY_REWRITE_ENABLED=true RAG_REWRITE_STRATEGY=multi_query \
      RAG_RERANK_ENABLED=true RAG_RERANK_TOP_N=20 RAG_HYBRID_ENABLED=false

  # ⑥ hybrid(向量+BM25) —— 单独看 hybrid 召回贡献
  run "$DS" hybrid \
      RAG_QUERY_REWRITE_ENABLED=false RAG_RERANK_ENABLED=false RAG_HYBRID_ENABLED=true

  # ⑦ hybrid + rerank —— hybrid 宽候选喂 rerank
  run "$DS" hybrid_rerank \
      RAG_QUERY_REWRITE_ENABLED=false RAG_HYBRID_ENABLED=true \
      RAG_RERANK_ENABLED=true RAG_RERANK_TOP_N=20
done

echo ""
echo "════════════════════════════════════════════════════"
echo "✅ 全部跑完 $(date)"
echo "结果已 append 到 evals/runs/history.jsonl(每条带 strategy)。"
echo "把本 log 或 history.jsonl 给 Claude 解读。"
echo "════════════════════════════════════════════════════"
