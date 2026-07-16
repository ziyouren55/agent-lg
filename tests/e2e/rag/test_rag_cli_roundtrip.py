"""E2E:真 embedding API + 双 CLI 独立进程往返。

跑法(需真 RAG_EMBEDDING_* 凭证 export 进环境,供子进程读):
    set -a; source .env; export E2E=true; set +a
    uv run pytest tests/e2e/rag/test_rag_cli_roundtrip.py -v -s --run-e2e

门控双闸:
- `@pytest.mark.e2e` → 项目 conftest 的 `--run-e2e` 开关(默认跳,与其他 E2E 一致)。
- `skipif(not E2E)` → 额外 env 开关;缺 key 时 xfail(strict=True) 不静默跳(fake-test-audit)。

python -m rag.build 建库 → python -m rag.search 独立进程查 → 断有命中。
验独立入口真能拉起、真召回(spec Q6 核心诉求)。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_HAS_E2E = os.environ.get("E2E", "").lower() in ("1", "true", "yes")
_HAS_KEY = bool(os.environ.get("RAG_EMBEDDING_API_KEY"))


@pytest.mark.e2e
@pytest.mark.skipif(not _HAS_E2E, reason="e2e requires E2E=true")
@pytest.mark.xfail(
    _HAS_E2E and not _HAS_KEY,
    strict=True,
    reason="E2E=true 但缺 RAG_EMBEDDING_API_KEY —— 不静默跳,标记 xfail-strict",
)
def test_build_then_search_cli_roundtrip(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "topic.md").write_text(
        "# Photosynthesis\n\nPlants convert sunlight into energy.",
        encoding="utf-8",
    )
    env = {**os.environ, "RAG_CHROMA_PATH": str(tmp_path / ".chroma")}

    build = subprocess.run(
        [sys.executable, "-m", "agent_lg.rag.build", "--source", str(docs)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr

    search = subprocess.run(
        [sys.executable, "-m", "agent_lg.rag.search", "how do plants make energy"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert search.returncode == 0, search.stderr
    # 命中并打印了 topic.md
    assert "topic.md" in search.stdout
