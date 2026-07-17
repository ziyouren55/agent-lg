# tests/unit/evals/test_dataset.py
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_lg.evals.dataset import identifier, load_dataset
from agent_lg.evals.models import Dataset, Qrel, Query


class TestIdentifier:
    def test_source_mode_ignores_section(self) -> None:
        assert identifier("a.md", "Intro", "source") == "a.md"

    def test_source_section_mode_combines(self) -> None:
        assert identifier("a.md", "Intro", "source_section") == "a.md\x1fIntro"

    def test_source_section_empty_section(self) -> None:
        assert identifier("a.md", "", "source_section") == "a.md\x1f"


class TestRelevantFor:
    def test_source_mode(self) -> None:
        ds = Dataset(
            name="t", match_mode="source",
            queries=[Query(query_id="q1", question="?")],
            qrels=[
                Qrel(query_id="q1", source="a.md", section="X", grade=2),
                Qrel(query_id="q1", source="b.md", grade=1),
                Qrel(query_id="q2", source="c.md", grade=1),
            ],
        )
        # 只取 q1 的,按 source 规约,section 被忽略
        assert ds.relevant_for("q1") == {"a.md": 2, "b.md": 1}

    def test_source_section_mode(self) -> None:
        ds = Dataset(
            name="t", match_mode="source_section",
            queries=[],
            qrels=[Qrel(query_id="q1", source="a.md", section="X", grade=1)],
        )
        assert ds.relevant_for("q1") == {"a.md\x1fX": 1}

    def test_no_qrels_returns_empty(self) -> None:
        ds = Dataset(name="t", match_mode="source", queries=[], qrels=[])
        assert ds.relevant_for("q1") == {}


class TestLoadDataset:
    def _write(self, root: Path, name: str) -> None:
        d = root / name
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(
            json.dumps({"name": name, "match_mode": "source"}), encoding="utf-8"
        )
        (d / "queries.jsonl").write_text(
            json.dumps({"query_id": "q1", "question": "如何切库?",
                        "reference_answer": "设 RAG_STORE_BACKEND"}) + "\n",
            encoding="utf-8",
        )
        (d / "qrels.jsonl").write_text(
            json.dumps({"query_id": "q1", "source": "docs/x.md",
                        "section": "", "grade": 1}) + "\n",
            encoding="utf-8",
        )

    def test_loads_all_parts(self, tmp_path: Path) -> None:
        self._write(tmp_path, "ds1")
        ds = load_dataset("ds1", root=tmp_path)
        assert ds.name == "ds1"
        assert ds.match_mode == "source"
        assert len(ds.queries) == 1
        assert ds.queries[0].question == "如何切库?"
        assert ds.queries[0].reference_answer == "设 RAG_STORE_BACKEND"
        assert len(ds.qrels) == 1
        assert ds.qrels[0].source == "docs/x.md"

    def test_missing_dataset_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_dataset("nope", root=tmp_path)
