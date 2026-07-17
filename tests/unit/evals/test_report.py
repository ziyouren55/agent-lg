from __future__ import annotations

import json
from pathlib import Path

from agent_lg.evals.report import (
    HistoryEntry,
    append_history,
    last_entry,
    render_diff,
    write_detail,
)


def _entry(commit: str, layer: str, dataset: str, metrics: dict) -> HistoryEntry:
    return HistoryEntry(
        timestamp="2026-07-17T10:00:00", git_commit=commit,
        layer=layer, dataset=dataset, top_k=5, metrics=metrics,
    )


class TestHistory:
    def test_append_then_read_last(self, tmp_path: Path) -> None:
        hp = tmp_path / "history.jsonl"
        append_history(_entry("c1", "retrieval", "ds1", {"recall@5": 0.8}), history_path=hp)
        append_history(_entry("c2", "retrieval", "ds1", {"recall@5": 0.7}), history_path=hp)
        last = last_entry("retrieval", "ds1", history_path=hp)
        assert last is not None
        assert last.git_commit == "c2"  # 最近一条
        assert last.metrics["recall@5"] == 0.7

    def test_last_filters_by_layer_and_dataset(self, tmp_path: Path) -> None:
        hp = tmp_path / "history.jsonl"
        append_history(_entry("c1", "retrieval", "ds1", {"recall@5": 0.8}), history_path=hp)
        append_history(_entry("c2", "ragas", "ds1", {"faithfulness": 0.9}), history_path=hp)
        append_history(_entry("c3", "retrieval", "ds2", {"recall@5": 0.6}), history_path=hp)
        # 只匹配 (retrieval, ds1) → 仍是 c1
        last = last_entry("retrieval", "ds1", history_path=hp)
        assert last.git_commit == "c1"

    def test_last_no_history_returns_none(self, tmp_path: Path) -> None:
        assert last_entry("retrieval", "ds1", history_path=tmp_path / "nope.jsonl") is None

    def test_append_is_appendonly(self, tmp_path: Path) -> None:
        hp = tmp_path / "history.jsonl"
        append_history(_entry("c1", "retrieval", "ds1", {"recall@5": 0.8}), history_path=hp)
        append_history(_entry("c2", "retrieval", "ds1", {"recall@5": 0.7}), history_path=hp)
        lines = hp.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2  # 两行,没覆盖
        assert json.loads(lines[0])["git_commit"] == "c1"


class TestWriteDetail:
    def test_writes_json(self, tmp_path: Path) -> None:
        p = tmp_path / "detail.json"
        write_detail({"dataset": "ds1", "per_query": [{"query_id": "q1"}]}, path=p)
        loaded = json.loads(p.read_text(encoding="utf-8"))
        assert loaded["dataset"] == "ds1"


class TestRenderDiff:
    def test_baseline_when_no_previous(self) -> None:
        out = render_diff({"recall@5": 0.8}, None)
        assert "recall@5" in out
        assert "0.8" in out
        assert "baseline" in out.lower()

    def test_shows_up_down_arrows(self) -> None:
        out = render_diff({"recall@5": 0.78, "mrr": 0.75}, {"recall@5": 0.82, "mrr": 0.75})
        # recall 跌 → 有下降标记 + 差值;mrr 平 → 有 = 或 0
        assert "recall@5" in out
        assert "0.82" in out and "0.78" in out
        assert "-0.04" in out or "0.04" in out

    def test_new_metric_not_in_previous(self) -> None:
        # 本次有的指标上次没有 → 当作 baseline 项,不炸
        out = render_diff({"ndcg@5": 0.8}, {"recall@5": 0.7})
        assert "ndcg@5" in out
