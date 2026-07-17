"""评测 CLI:python -m agent_lg.evals <subcommand>。

副作用(时间戳、git commit、文件写)集中在此层;纯逻辑层不碰。
run_retrieval_cli 把 now/commit/路径都做成注入参,便于单测编排而不落真副作用。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from agent_lg.evals.dataset import load_dataset
from agent_lg.evals.report import (
    HistoryEntry,
    append_history,
    last_entry,
    render_diff,
    write_detail,
)
from agent_lg.evals.retrieval import RetrievalResult, run_retrieval

_DEFAULT_RUNS = Path("evals/runs")


def git_commit() -> str:
    """当前短 commit;非 git / 失败 → 'unknown'。副作用隔离在 CLI 层。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def now_iso() -> str:
    """返回当前 UTC 时间 ISO 格式。副作用隔离在 CLI 层。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ts_for_filename(now: str) -> str:
    """ISO 时间戳 → 文件名安全片段(去掉冒号等)。"""
    return now.replace(":", "").replace("+", "").replace("-", "")


def run_retrieval_cli(
    dataset_name: str,
    *,
    top_k: int,
    k_values: list[int],
    runs_dir: Path,
    now: str,
    commit: str,
    datasets_root: Path | None = None,
    search_fn=None,
) -> RetrievalResult:
    """A 层评测编排(可测):加载→评测→写 history+详细→打印 diff。now/commit 注入。"""
    ds = load_dataset(dataset_name, root=datasets_root)
    kwargs = {} if search_fn is None else {"search_fn": search_fn}
    result = run_retrieval(ds, top_k=top_k, k_values=k_values, **kwargs)

    entry = HistoryEntry(
        timestamp=now, git_commit=commit, layer="retrieval",
        dataset=dataset_name, top_k=top_k, metrics=result.macro,
    )
    prev = last_entry("retrieval", dataset_name, history_path=runs_dir / "history.jsonl")
    append_history(entry, history_path=runs_dir / "history.jsonl")
    write_detail(
        result.model_dump(),
        path=runs_dir / f"{_ts_for_filename(now)}-retrieval-{dataset_name}.json",
    )

    print(f"\n retrieval 评测 · dataset={dataset_name} · top_k={top_k} · {commit}\n")
    print(render_diff(result.macro, prev.metrics if prev else None))
    print()
    return result


def main(argv: list[str] | None = None) -> int:
    """argparse 入口;取真 now/commit 再调 run_retrieval_cli。"""
    parser = argparse.ArgumentParser(prog="agent_lg.evals", description="RAG 评测基线")
    sub = parser.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("retrieval", help="A 层检索评测")
    r.add_argument("--dataset", required=True)
    r.add_argument("--top-k", type=int, default=5)
    r.add_argument("--k-values", default="1,3,5", help="逗号分隔,如 1,3,5")

    args = parser.parse_args(argv)
    if args.cmd == "retrieval":
        k_values = [int(x) for x in args.k_values.split(",") if x.strip()]
        try:
            run_retrieval_cli(
                args.dataset, top_k=args.top_k, k_values=k_values,
                runs_dir=_DEFAULT_RUNS, now=now_iso(), commit=git_commit(),
            )
        finally:
            from agent_lg.rag.store import close_qdrant_clients
            close_qdrant_clients()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
