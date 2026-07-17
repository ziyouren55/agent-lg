"""数据集加载 + 标识规约。identifier 是 source/section→标识的单一权威。"""

from __future__ import annotations

import json
from pathlib import Path

from agent_lg.evals.models import Dataset, MatchMode, Qrel, Query

_SEP = "\x1f"  # unit separator,section 路径里不会出现,做复合键分隔符
_DEFAULT_ROOT = Path("evals/datasets")


def identifier(source: str, section: str, match_mode: MatchMode) -> str:
    """source/section → 命中判定标识。retrieval 与 relevant_for 都用它,口径唯一。"""
    if match_mode == "source_section":
        return f"{source}{_SEP}{section}"
    return source


def _read_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(ln) for ln in lines if ln.strip()]


def load_dataset(name: str, *, root: Path | None = None) -> Dataset:
    """加载 <root>/<name>/{manifest,queries,qrels}。root 可注入(测试)。"""
    base = (root or _DEFAULT_ROOT) / name
    if not base.is_dir():
        raise FileNotFoundError(f"评测数据集不存在:{base}")
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    queries = [Query(**r) for r in _read_jsonl(base / "queries.jsonl")]
    qrels = [Qrel(**r) for r in _read_jsonl(base / "qrels.jsonl")]
    return Dataset(
        name=manifest["name"],
        match_mode=manifest.get("match_mode", "source"),
        queries=queries,
        qrels=qrels,
    )
