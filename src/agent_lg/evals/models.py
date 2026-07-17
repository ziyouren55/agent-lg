"""评测数据集内存模型(qrels 式)。命中判定按 source(±section),非 chunk_id。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

MatchMode = Literal["source", "source_section"]


class Query(BaseModel):
    query_id: str
    question: str
    reference_answer: str = ""  # B 层 ragas 用;A 层不用


class Qrel(BaseModel):
    query_id: str
    source: str
    section: str = ""
    grade: int = 1  # ≥1 表示相关


class Dataset(BaseModel):
    name: str
    match_mode: MatchMode = "source"
    queries: list[Query]
    qrels: list[Qrel]

    def relevant_for(self, query_id: str) -> dict[str, int]:
        """该 query 的 qrels 按 match_mode 规约成 {标识: grade}。"""
        from agent_lg.evals.dataset import identifier

        out: dict[str, int] = {}
        for q in self.qrels:
            if q.query_id != query_id:
                continue
            key = identifier(q.source, q.section, self.match_mode)
            out[key] = q.grade
        return out
