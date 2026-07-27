"""评测报告:history append-only 读写 + 详细结果存盘 + diff 渲染。

纯逻辑:只收已注入好的 timestamp/git_commit(在 HistoryEntry 里),不自己取时间/commit。
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel


class HistoryEntry(BaseModel):
    timestamp: str
    git_commit: str
    layer: str  # "retrieval" | "ragas"
    dataset: str
    top_k: int
    metrics: dict[str, float]
    strategy: str = ""  # 策略档名(baseline/hybrid/rerank...);默认空串向后兼容旧 history 行


def append_history(entry: HistoryEntry, *, history_path: Path) -> None:
    """追加一行 JSON 到 history。父目录不存在则建。append-only,不覆盖。"""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")


def last_entry(
    layer: str, dataset: str, *, history_path: Path, strategy: str = ""
) -> HistoryEntry | None:
    """返回最近一条同 (layer, dataset, strategy) 的记录;无(含文件不存在)→ None。

    strategy 纳入匹配键:sweep 交错跑多策略档时,render_diff 的基线必须是同策略
    上一次,而非任意上一条(否则箭头拿错基线,涨跌完全失真)。默认空串匹配无策略
    标注的旧数据/旧调用。
    """
    if not history_path.exists():
        return None
    found: HistoryEntry | None = None
    for line in history_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = HistoryEntry.model_validate_json(line)
        if e.layer == layer and e.dataset == dataset and e.strategy == strategy:
            found = e  # 覆盖式取到最后一条匹配
    return found


def write_detail(result_json: dict, *, path: Path) -> None:
    """本次详细结果(含 per_query)单独存文件,便于排查某题。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def render_diff(
    current: dict[str, float], previous: dict[str, float] | None
) -> str:
    """渲染指标 + 和上次的涨跌箭头。previous=None → baseline(无历史可比)。"""
    lines: list[str] = []
    for name in current:
        cur = current[name]
        if previous is None or name not in previous:
            lines.append(f"  {name:<16} {cur:.4f}  (baseline, 无历史可比)")
            continue
        prev = previous[name]
        delta = cur - prev
        if delta > 1e-9:
            arrow = "⬆"
        elif delta < -1e-9:
            arrow = "⬇"
        else:
            arrow = "="
        lines.append(
            f"  {name:<16} {prev:.4f} → {cur:.4f}  {arrow} {delta:+.4f}"
        )
    return "\n".join(lines)
