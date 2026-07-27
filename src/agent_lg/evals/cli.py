"""评测 CLI:python -m agent_lg.evals <subcommand>。

副作用(时间戳、git commit、文件写)集中在此层;纯逻辑层不碰。
run_retrieval_cli 把 now/commit/路径都做成注入参,便于单测编排而不落真副作用。
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

from agent_lg.evals.dataset import load_dataset
from agent_lg.evals.ragas_eval import RagasResult, run_ragas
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
    strategy: str = "",
    concurrency: int = 1,
) -> RetrievalResult:
    """A 层评测编排(可测):加载→评测→写 history+详细→打印 diff。now/commit 注入。"""
    ds = load_dataset(dataset_name, root=datasets_root)
    kwargs = {} if search_fn is None else {"search_fn": search_fn}
    result = run_retrieval(
        ds, top_k=top_k, k_values=k_values, concurrency=concurrency, **kwargs
    )

    entry = HistoryEntry(
        timestamp=now, git_commit=commit, layer="retrieval",
        dataset=dataset_name, top_k=top_k, metrics=result.macro, strategy=strategy,
    )
    prev = last_entry(
        "retrieval", dataset_name, history_path=runs_dir / "history.jsonl",
        strategy=strategy,
    )
    append_history(entry, history_path=runs_dir / "history.jsonl")
    write_detail(
        result.model_dump(),
        path=runs_dir / f"{_ts_for_filename(now)}-retrieval-{dataset_name}.json",
    )

    label = f" · {strategy}" if strategy else ""
    print(f"\n retrieval 评测 · dataset={dataset_name}{label} · top_k={top_k} · {commit}\n")
    print(render_diff(result.macro, prev.metrics if prev else None))
    print()
    return result


def _default_answer_fn(chat_model: object) -> Callable[[str, list[str]], Awaitable[str]]:
    """用项目 LLM 按 (question, contexts) 生成答案。async(评测并发)。"""
    async def _answer(question: str, contexts: list[str]) -> str:
        joined = "\n\n".join(contexts)
        prompt = (
            f"基于以下资料回答问题,只用资料内容,不要编造。\n\n资料:\n{joined}\n\n问题:{question}"
        )
        resp = await chat_model.ainvoke(prompt)  # type: ignore[union-attr]
        return str(resp.content)
    return _answer


class _AsyncEmbedderAdapter:
    """把项目的同步 Embedder 适配出 ragas 需要的 async 接口(aembed_*)。

    根因:ragas 内部走 `await embeddings.aembed_documents(...)`,而项目的
    `Embedder` Protocol 只声明同步方法(主检索链路从不用 async embedding,是符合
    项目契约的)。缺陷不在 rag 层,而在"喂给 ragas 的对象不满足 ragas 的接口预期"——
    按分层原则,适配隔离在消费 ragas 的 evals 层,rag 主链路零改动。

    同步方法直接透传;async 方法在 async def 里调同步实现(embedding 是网络 IO,
    同步调用不阻塞事件循环之外的评测流程,评测是离线批处理不追求并发吞吐)。
    """

    def __init__(self, embedder: object) -> None:
        self._e = embedder

    def embed_query(self, text: str) -> list[float]:
        return self._e.embed_query(text)  # type: ignore[union-attr]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._e.embed_documents(texts)  # type: ignore[union-attr]

    async def aembed_query(self, text: str) -> list[float]:
        return self._e.embed_query(text)  # type: ignore[union-attr]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._e.embed_documents(texts)  # type: ignore[union-attr]


def _default_evaluate_fn(
    chat_model: object, embedder: object
) -> Callable[[list[dict]], dict[str, float]]:
    """真实 ragas judge:样本→ragas Dataset→evaluate(注入 LLM/embedding)。只在 main() 装配。

    shim 注入在此函数体内、import ragas 之前——隔离 ragas 0.2.15 硬 import 已被
    langchain-community 0.4.2 删除的 vertexai 模块。项目不用 vertex，占位类永不实际调用。
    单测走注入的 fake evaluate_fn,不经此函数,因此 shim 不影响单测。

    embedder 用 _AsyncEmbedderAdapter 包一层:ragas 走 async embedding 接口,项目
    Embedder 只有同步方法,不包会让 answer_correctness 的语义相似度那半炸成 nan。
    """
    def _evaluate(samples: list[dict]) -> dict[str, float]:
        # --- shim: ragas 0.2.15 硬 import 已被 langchain-community 0.4.2 删除的
        # vertexai chat model。项目不用 vertex，注入占位模块让 ragas 顶层 import 通过。
        # 隔离在此处、import ragas 之前，不污染依赖树、不影响单测(单测走注入的 fake)。
        import sys
        import types
        if "langchain_community.chat_models.vertexai" not in sys.modules:
            _fake = types.ModuleType("langchain_community.chat_models.vertexai")
            class ChatVertexAI:  # noqa: N801 — 占位，仅供 ragas 顶层 import 通过，永不实例化
                pass
            _fake.ChatVertexAI = ChatVertexAI
            sys.modules["langchain_community.chat_models.vertexai"] = _fake
        # --- shim 结束 ---

        from datasets import Dataset as HFDataset
        from ragas import evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            answer_correctness,
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
        from ragas.run_config import RunConfig

        ds = HFDataset.from_list(samples)
        wrapped_llm = LangchainLLMWrapper(chat_model)  # type: ignore[arg-type]
        wrapped_emb = LangchainEmbeddingsWrapper(_AsyncEmbedderAdapter(embedder))  # type: ignore[arg-type]
        result = evaluate(
            ds,
            metrics=[faithfulness, answer_relevancy, answer_correctness,
                     context_recall, context_precision],
            llm=wrapped_llm,
            embeddings=wrapped_emb,
            run_config=RunConfig(max_workers=8),
        )
        df = result.to_pandas()
        metric_names = [
            "faithfulness", "answer_relevancy", "answer_correctness",
            "context_recall", "context_precision",
        ]
        return {
            name: float(df[name].mean())
            for name in metric_names
            if name in df.columns
        }
    return _evaluate


async def run_ragas_cli(
    dataset_name: str,
    *,
    top_k: int,
    runs_dir: Path,
    now: str,
    commit: str,
    datasets_root: Path | None = None,
    search_fn: object = None,
    answer_fn: object = None,
    evaluate_fn: object = None,
) -> RagasResult:
    """B 层 ragas 评测编排(可测):加载→run_ragas→写 history+详细→打印 diff。now/commit 注入。"""
    ds = load_dataset(dataset_name, root=datasets_root)
    kwargs: dict = {}
    if search_fn is not None:
        kwargs["search_fn"] = search_fn
    if answer_fn is not None:
        kwargs["answer_fn"] = answer_fn
    if evaluate_fn is not None:
        kwargs["evaluate_fn"] = evaluate_fn
    result = await run_ragas(ds, top_k=top_k, **kwargs)

    entry = HistoryEntry(
        timestamp=now, git_commit=commit, layer="ragas",
        dataset=dataset_name, top_k=top_k, metrics=result.macro,
    )
    prev = last_entry("ragas", dataset_name, history_path=runs_dir / "history.jsonl")
    append_history(entry, history_path=runs_dir / "history.jsonl")
    write_detail(
        result.model_dump(),
        path=runs_dir / f"{_ts_for_filename(now)}-ragas-{dataset_name}.json",
    )

    print(f"\n ragas 评测 · dataset={dataset_name} · top_k={top_k} · {commit}\n")
    print("(注:context_recall/precision 为 LLM 语义参考口径,权威 recall 见 retrieval 层)\n")
    print(render_diff(result.macro, prev.metrics if prev else None))
    print()
    return result


def main(argv: list[str] | None = None) -> int:
    """argparse 入口;取真 now/commit 再调 run_retrieval_cli / run_ragas_cli。"""
    parser = argparse.ArgumentParser(prog="agent_lg.evals", description="RAG 评测基线")
    sub = parser.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("retrieval", help="A 层检索评测")
    r.add_argument("--dataset", required=True)
    r.add_argument("--top-k", type=int, default=5)
    r.add_argument("--k-values", default="1,3,5", help="逗号分隔,如 1,3,5")
    r.add_argument("--strategy", default="", help="策略档名(sweep 用,如 baseline/hybrid)")
    r.add_argument("--concurrency", type=int, default=1, help="题级并发线程数(默认 1 串行)")

    ra = sub.add_parser("ragas", help="B 层 ragas 评测")
    ra.add_argument("--dataset", required=True)
    ra.add_argument("--top-k", type=int, default=5)

    args = parser.parse_args(argv)
    if args.cmd == "retrieval":
        k_values = [int(x) for x in args.k_values.split(",") if x.strip()]
        try:
            run_retrieval_cli(
                args.dataset, top_k=args.top_k, k_values=k_values,
                runs_dir=_DEFAULT_RUNS, now=now_iso(), commit=git_commit(),
                strategy=args.strategy, concurrency=args.concurrency,
            )
        finally:
            from agent_lg.rag.store import close_qdrant_clients
            close_qdrant_clients()
        return 0

    if args.cmd == "ragas":
        from agent_lg.llm.factory import create_chat_model
        from agent_lg.rag.search import search as _search
        from agent_lg.rag.service import build_embedder
        from agent_lg.rag.settings import RagSettings
        chat = create_chat_model()
        embedder = build_embedder(RagSettings())
        try:
            asyncio.run(run_ragas_cli(
                args.dataset, top_k=args.top_k, runs_dir=_DEFAULT_RUNS,
                now=now_iso(), commit=git_commit(), search_fn=_search,
                answer_fn=_default_answer_fn(chat),
                evaluate_fn=_default_evaluate_fn(chat, embedder),
            ))
        finally:
            from agent_lg.rag.store import close_qdrant_clients
            close_qdrant_clients()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
