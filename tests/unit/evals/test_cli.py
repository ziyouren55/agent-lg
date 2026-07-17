from __future__ import annotations

import json
from pathlib import Path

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
    # 第二次报告应含 diff 箭头(1.0 → 0.0)
    assert "1.0000 → 0.0000" in out or "→ 0.0000" in out


def test_ragas_cli_writes_history_layer_ragas(tmp_path: Path, capsys) -> None:
    from agent_lg.evals.cli import run_ragas_cli

    datasets_root = tmp_path / "datasets"
    _seed_ragas_dataset(datasets_root)
    runs_dir = tmp_path / "runs"

    res = run_ragas_cli(
        "ds1", top_k=5, runs_dir=runs_dir, datasets_root=datasets_root,
        now="2026-07-17T10:00:00", commit="abc",
        search_fn=lambda q, **k: [RetrievedChunk(source="a.md", section="", text="C", score=0.9)],
        answer_fn=lambda q, ctx: "GEN",
        evaluate_fn=lambda samples: {
            "faithfulness": 0.9, "answer_relevancy": 0.8, "answer_correctness": 0.7,
            "context_recall": 0.85, "context_precision": 0.75},
    )
    entry = json.loads((runs_dir / "history.jsonl").read_text().splitlines()[0])
    assert entry["layer"] == "ragas"
    assert entry["metrics"]["faithfulness"] == 0.9
    assert res.macro["context_recall"] == 0.85
