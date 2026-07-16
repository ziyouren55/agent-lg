"""离线索引构建脚本。

用法:
    uv run python -m agent_lg.rag.build --source ./my-docs
    uv run python -m agent_lg.rag.build --source ./docs --source ./notes
    uv run python -m agent_lg.rag.build --source ./my-docs --rebuild

进度走 print(emoji 比 logger 直观);indexer 内部细日志走 logger。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agent_lg.rag.indexer import build_index
from agent_lg.rag.settings import RagSettings


def main() -> int:
    parser = argparse.ArgumentParser(description="构建本地文档向量索引")
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        type=Path,
        help="要索引的目录,可多次传入",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="删除现有索引后全量重建(增量出问题时的逃生通道)",
    )
    args = parser.parse_args()

    for src in args.source:
        if not src.is_dir():
            print(f"❌ {src} 不是目录", file=sys.stderr)
            return 2

    settings = RagSettings()
    if settings.store_backend == "qdrant":
        store_path: str = settings.qdrant_url if settings.qdrant_url else str(settings.qdrant_path)
    else:
        store_path = str(settings.chroma_path)
    print(f"📦 索引目录: {store_path}")
    print(f"📄 source: {', '.join(str(s) for s in args.source)}")
    print(f"🔄 模式: {'全量重建' if args.rebuild else '增量更新'}")

    try:
        stats = build_index(args.source, settings=settings, rebuild=args.rebuild)
    finally:
        from agent_lg.rag.store import close_qdrant_clients

        close_qdrant_clients()

    print(
        f"✅ 完成: +{stats.added} 新增, "
        f"-{stats.deleted} 删除, ={stats.unchanged} 未变"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
