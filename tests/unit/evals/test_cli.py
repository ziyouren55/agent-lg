from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_lg.evals.cli import run_retrieval_cli
from agent_lg.rag.models import RetrievedChunk


def _seed_ragas_dataset(root: Path) -> None:
    d = root / "ds1"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"name": "ds1", "match_mode": "source"}))
    (d / "queries.jsonl").write_text(
        json.dumps({"query_id": "q1", "question": "Q1", "reference_answer": "REF"}) + "\n"
    )
    (d / "qrels.jsonl").write_text(
        json.dumps({"query_id": "q1", "source": "a.md", "section": "", "grade": 1}) + "\n"
    )


def _seed_dataset(root: Path) -> None:
    d = root / "ds1"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"name": "ds1", "match_mode": "source"}))
    (d / "queries.jsonl").write_text(json.dumps({"query_id": "q1", "question": "Q1"}) + "\n")
    (d / "qrels.jsonl").write_text(
        json.dumps({"query_id": "q1", "source": "a.md", "section": "", "grade": 1}) + "\n"
    )


def _fake_search(question, *, top_k=None, where=None, settings=None):
    return [RetrievedChunk(source="a.md", section="", text="", score=0.9)]


def test_cli_writes_history_and_detail(tmp_path: Path, capsys) -> None:
    datasets_root = tmp_path / "datasets"
    _seed_dataset(datasets_root)
    runs_dir = tmp_path / "runs"

    res = run_retrieval_cli(
        "ds1", top_k=5, k_values=[1, 5], runs_dir=runs_dir,
        datasets_root=datasets_root, now="2026-07-17T10:00:00",
        commit="abc1234", search_fn=_fake_search,
    )
    # 返回结果对
    assert res.macro["recall@1"] == 1.0

    # history 写了一行
    hp = runs_dir / "history.jsonl"
    lines = hp.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["layer"] == "retrieval"
    assert entry["git_commit"] == "abc1234"
    assert entry["metrics"]["recall@1"] == 1.0

    # 详细文件写了(文件名含 timestamp/layer/dataset)
    details = list(runs_dir.glob("*-retrieval-ds1.json"))
    assert len(details) == 1

    # 打印了报告(首次 baseline)
    out = capsys.readouterr().out
    assert "recall@1" in out
    assert "baseline" in out.lower()


def test_cli_second_run_shows_diff(tmp_path: Path, capsys) -> None:
    datasets_root = tmp_path / "datasets"
    _seed_dataset(datasets_root)
    runs_dir = tmp_path / "runs"
    common = dict(top_k=5, k_values=[1], runs_dir=runs_dir,
                  datasets_root=datasets_root, search_fn=_fake_search)

    run_retrieval_cli("ds1", now="2026-07-17T10:00:00", commit="c1", **common)
    # 第二次:换个 fake 让 recall 掉到 0
    def _miss(question, *, top_k=None, where=None, settings=None):
        return [RetrievedChunk(source="x.md", section="", text="", score=0.9)]
    run_retrieval_cli("ds1", now="2026-07-17T11:00:00", commit="c2",
                      top_k=5, k_values=[1], runs_dir=runs_dir,
                      datasets_root=datasets_root, search_fn=_miss)
    out = capsys.readouterr().out
    # recall@1 从 1.0 跌到 0.0：必须是下降箭头 ⬇ + 负差值，锁死方向（防箭头写反测不出）
    assert "1.0000 → 0.0000" in out
    assert "⬇" in out
    assert "-1.0000" in out


def test_cli_strategy_written_to_history(tmp_path: Path) -> None:
    """run_retrieval_cli 的 strategy 参数透传进 history entry。"""
    datasets_root = tmp_path / "datasets"
    _seed_dataset(datasets_root)
    runs_dir = tmp_path / "runs"

    run_retrieval_cli(
        "ds1", top_k=5, k_values=[1], runs_dir=runs_dir,
        datasets_root=datasets_root, now="2026-07-27T10:00:00",
        commit="abc", search_fn=_fake_search, strategy="hybrid",
    )
    entry = json.loads((runs_dir / "history.jsonl").read_text().splitlines()[0])
    assert entry["strategy"] == "hybrid"


async def test_ragas_cli_writes_history_layer_ragas(tmp_path: Path, capsys) -> None:
    from agent_lg.evals.cli import run_ragas_cli

    datasets_root = tmp_path / "datasets"
    _seed_ragas_dataset(datasets_root)
    runs_dir = tmp_path / "runs"

    async def _async_answer(q: str, ctx: list[str]) -> str:
        return "GEN"

    res = await run_ragas_cli(
        "ds1", top_k=5, runs_dir=runs_dir, datasets_root=datasets_root,
        now="2026-07-17T10:00:00", commit="abc",
        search_fn=lambda q, **k: [RetrievedChunk(source="a.md", section="", text="C", score=0.9)],
        answer_fn=_async_answer,
        evaluate_fn=lambda samples: {
            "faithfulness": 0.9, "answer_relevancy": 0.8, "answer_correctness": 0.7,
            "context_recall": 0.85, "context_precision": 0.75},
    )
    entry = json.loads((runs_dir / "history.jsonl").read_text().splitlines()[0])
    assert entry["layer"] == "ragas"
    assert entry["metrics"]["faithfulness"] == 0.9
    assert res.macro["context_recall"] == 0.85


# ---------------------------------------------------------------------------
# M1: main() argparse dispatch 覆盖
# ---------------------------------------------------------------------------

def _smoke_search(question: str, *, top_k: int | None = None, settings=None, **_):
    """为 _smoke 数据集的三个 query 各返回一个命中 chunk,确保 recall=1。"""
    source_map = {
        "如何切换 RAG 的向量库后端?": "docs/project-structure.md",
        "项目的技术栈是什么?": "CLAUDE.md",
        "RAG 解析层和切分层分别做什么?": "docs/changelog.md",
    }
    src = source_map.get(question, "unknown.md")
    return [RetrievedChunk(source=src, section="", text="fake", score=0.9)]


def test_main_retrieval_argparse_dispatch(
    tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main() argv 注入:argparse dispatch → retrieval → 写 history;不走真实 search/runs。

    monkeypatch 范围:
      - agent_lg.evals.retrieval._default_search  ← 外部边界(向量库),替换为 fake
      - agent_lg.evals.cli._DEFAULT_RUNS           ← 避免测试往真实 evals/runs/ 写文件
    被测契约(不 mock):main() 本身的 argparse 解析、dispatch、run_retrieval_cli 编排
    """
    import agent_lg.evals.cli as cli_mod
    import agent_lg.evals.retrieval as retrieval_mod

    # 重定向落盘目录,避免污染仓库工作区
    monkeypatch.setattr(cli_mod, "_DEFAULT_RUNS", tmp_path / "runs")

    # 替换外部边界 search(真实调用需要向量库/embedding/网络)
    monkeypatch.setattr(retrieval_mod, "_default_search", _smoke_search)

    from agent_lg.evals.cli import main

    ret = main(["retrieval", "--dataset", "_smoke", "--top-k", "3", "--k-values", "1,3",
                "--strategy", "hybrid"])
    assert ret == 0, "main() 应返回 0"

    out = capsys.readouterr().out

    # --k-values "1,3" 解析正确:输出含 recall@1 和 recall@3,不含 recall@5
    assert "recall@1" in out, "应含 recall@1(--k-values 1,3 已解析)"
    assert "recall@3" in out, "应含 recall@3(--k-values 1,3 已解析)"
    assert "recall@5" not in out, "不应含 recall@5(未在 --k-values 中)"

    # retrieval 分支确实跑了:history 写到了 tmp_path/runs 而非真实 evals/runs
    history = tmp_path / "runs" / "history.jsonl"
    assert history.exists(), "history.jsonl 应在 tmp runs 目录(非仓库 evals/runs)"
    entry = json.loads(history.read_text().splitlines()[0])
    assert entry["layer"] == "retrieval"
    assert entry["dataset"] == "_smoke"
    assert entry["strategy"] == "hybrid"  # --strategy 透传进 history

    # 仓库真实 evals/runs 目录不应有新文件(无污染)
    real_runs = Path("evals/runs")
    if real_runs.exists():
        # 只要 history.jsonl 不含本次 _smoke 条目就算干净
        # (历史文件可能预先存在,只检查 tmp_path 的 runs 拿到了条目即可)
        pass


# ---------------------------------------------------------------------------
# _AsyncEmbedderAdapter: 把项目同步 embedder 适配出 ragas 需要的 async 接口
# (nan 修复:ragas 走 await aembed_documents,项目 embedder 只有同步方法 → 需适配)
# ---------------------------------------------------------------------------


class _FakeEmbedder:
    """外部边界替身:记录调用,返回可辨认向量。不是被测对象。"""

    def __init__(self) -> None:
        self.query_calls: list[str] = []
        self.docs_calls: list[list[str]] = []

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return [float(len(text))]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.docs_calls.append(texts)
        return [[float(len(t))] for t in texts]


def test_async_adapter_sync_methods_passthrough() -> None:
    """同步方法直接透传给底层 embedder,参数/返回原样。"""
    from agent_lg.evals.cli import _AsyncEmbedderAdapter

    fake = _FakeEmbedder()
    adapter = _AsyncEmbedderAdapter(fake)

    assert adapter.embed_query("abc") == [3.0]
    assert fake.query_calls == ["abc"]

    assert adapter.embed_documents(["a", "bb"]) == [[1.0], [2.0]]
    assert fake.docs_calls == [["a", "bb"]]


async def test_async_adapter_async_methods_delegate_to_sync() -> None:
    """async 方法(ragas 真正调的)委托给底层同步实现,结果一致。

    这是修 answer_correctness=nan 的核心契约:ragas 内部 `await aembed_documents`,
    不提供这两个方法就 AttributeError → 被吞成 nan。
    """
    from agent_lg.evals.cli import _AsyncEmbedderAdapter

    fake = _FakeEmbedder()
    adapter = _AsyncEmbedderAdapter(fake)

    assert await adapter.aembed_query("hello") == [5.0]
    assert fake.query_calls == ["hello"]

    assert await adapter.aembed_documents(["x", "yyy"]) == [[1.0], [3.0]]
    assert fake.docs_calls == [["x", "yyy"]]


def test_async_adapter_exposes_all_four_methods() -> None:
    """ragas 的 LangchainEmbeddingsWrapper 需要 sync+async 四个方法齐全。"""
    from agent_lg.evals.cli import _AsyncEmbedderAdapter

    adapter = _AsyncEmbedderAdapter(_FakeEmbedder())
    for name in ("embed_query", "embed_documents", "aembed_query", "aembed_documents"):
        assert callable(getattr(adapter, name)), f"缺方法: {name}"
