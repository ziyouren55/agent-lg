"""RAG 评测基线子系统。

A 层(retrieval,确定性护栏)+ B 层(ragas,语义参考),共用 report/history/diff。
消费 agent_lg.rag 公开 API,不反向依赖。

注意:B 层(ragas_eval / cli ragas 子命令)不在此处导出——ragas 有 import 兼容
问题,走注入方式在 cli.py 内部懒加载,不从包顶层触发。
"""

from __future__ import annotations

from agent_lg.evals.dataset import identifier, load_dataset
from agent_lg.evals.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k
from agent_lg.evals.models import Dataset, MatchMode, Qrel, Query
from agent_lg.evals.report import (
    HistoryEntry,
    append_history,
    last_entry,
    render_diff,
    write_detail,
)
from agent_lg.evals.retrieval import RetrievalResult, run_retrieval

__all__ = [
    "Dataset",
    "MatchMode",
    "Qrel",
    "Query",
    "HistoryEntry",
    "RetrievalResult",
    "append_history",
    "identifier",
    "last_entry",
    "load_dataset",
    "mrr",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "render_diff",
    "run_retrieval",
    "write_detail",
]
