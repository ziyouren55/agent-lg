"""B 层真跑 ragas:真 LLM judge。E2E=true 门控;缺 key xfail(strict)不静默 skip(红线三)。

跑法(需真 LLM_API_KEY + RAG_EMBEDDING_API_KEY + 已 build 好的 _smoke 数据集):
    set -a; source .env; export E2E=true; set +a
    uv run pytest tests/e2e/evals/test_ragas_e2e.py -v -s --run-e2e

门控双闸:
- @pytest.mark.e2e → 项目 conftest 的 --run-e2e 开关(默认跳,与其他 E2E 一致)。
- skipif(not E2E) → 额外 env 开关;缺 key 时 xfail(strict=True) 不静默跳(fake-test-audit 红线三)。

E2E 通路经过 _default_evaluate_fn(含 shim),验证 shim + ragas 真调用端到端正常。
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

_HAS_E2E = os.environ.get("E2E", "").lower() in ("1", "true", "yes")
_HAS_KEYS = bool(os.environ.get("LLM_API_KEY")) and bool(
    os.environ.get("RAG_EMBEDDING_API_KEY")
)


@pytest.mark.e2e
@pytest.mark.skipif(not _HAS_E2E, reason="e2e requires E2E=true")
@pytest.mark.xfail(
    _HAS_E2E and not _HAS_KEYS,
    strict=True,
    reason="E2E=true 但缺 LLM_API_KEY 或 RAG_EMBEDDING_API_KEY —— 不静默跳,标记 xfail-strict",
)
def test_ragas_e2e_produces_metrics(tmp_path: Path) -> None:
    """需已 build 好索引 + 一个 _smoke 数据集。真跑一遍出五指标,写 history。"""
    from agent_lg.evals.cli import (
        _default_answer_fn,
        _default_evaluate_fn,
        git_commit,
        now_iso,
        run_ragas_cli,
    )
    from agent_lg.llm.factory import create_chat_model
    from agent_lg.rag.search import search
    from agent_lg.rag.service import build_embedder
    from agent_lg.rag.settings import RagSettings

    chat = create_chat_model()
    embedder = build_embedder(RagSettings())
    res = asyncio.run(run_ragas_cli(
        "_smoke",
        top_k=5,
        runs_dir=tmp_path,
        now=now_iso(),
        commit=git_commit(),
        datasets_root=Path("evals/datasets"),
        search_fn=search,
        answer_fn=_default_answer_fn(chat),
        evaluate_fn=_default_evaluate_fn(chat, embedder),
    ))
    assert set(res.macro).issubset({
        "faithfulness", "answer_relevancy", "answer_correctness",
        "context_recall", "context_precision",
    })
    assert (tmp_path / "history.jsonl").exists()
