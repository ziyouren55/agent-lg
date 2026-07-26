"""增量索引构建。

核心是 _chunk_id 三元组哈希 + store.existing_ids() 做 diff:
- 新 ids = 当前扫到的 chunk_id 集合
- 旧 ids = 库里现有的 chunk_id 集合(store.existing_ids())
- to_add = new - old(走 embedding API)
- to_delete = old - new(对应文件删/改)
- unchanged = new ∩ old(直接跳过)

事实来源是 VectorStore.existing_ids(),不存独立 manifest——少一个状态
文件少一类不一致问题。

单文件读/切失败 → log warning 跳过,不阻断整次 build。
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from agent_lg.rag.metadata import path_prefixes, section_prefixes
from agent_lg.rag.service import (
    build_embedder,
    build_parser,
    build_splitter,
    build_sparse_retriever,
    build_store,
)
from agent_lg.rag.settings import RagSettings
from agent_lg.rag.splitter import Chunk
from agent_lg.errors.types import ConfigError

_logger = logging.getLogger(__name__)

_DEFAULT_PATTERNS = ("*.md", "*.markdown", "*.txt", "*.docx", "*.pdf")


@dataclass(frozen=True)
class BuildStats:
    """一次 build 的输出统计。

    added:     本次新加进库的 chunk 数(走了 embedding API)
    deleted:   本次从库里删除的 chunk 数(对应文件删/改)
    unchanged: 内容没变,跳过 embedding 的 chunk 数
    """

    added: int
    deleted: int
    unchanged: int


def _chunk_id(source: str, section: str, text: str) -> str:
    """sha256(source + section + text)[:16]。

    三元组保证:
    - 同一文本在不同文件 → 不同 id(避免后写覆盖前写丢源)
    - 同一文件同一段落改一行 → 文本变 → id 变 → 走 add 重 embed
    - 不用 file mtime:mtime 不稳(git checkout 会改但内容没变),
      内容 hash 是天然幂等的判等依据。
    """
    payload = f"{source}\x00{section}\x00{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _iter_files(root: Path) -> Iterator[Path]:
    for pattern in _DEFAULT_PATTERNS:
        yield from root.rglob(pattern)


def _embed_text(chunk: Chunk, *, embed_with_section: bool) -> str:
    """决定喂给 embedding 的文本。section 开关在这里集中处理。"""
    if embed_with_section and chunk.section:
        return f"{chunk.section}\n\n{chunk.text}"
    return chunk.text


def _relative_source(path: Path, root: Path) -> str:
    """文件相对 root 的路径。root 外的文件用绝对路径。"""
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _chunk_meta(ch: Chunk) -> dict[str, object]:
    """构建 chunk 的 metadata,仅包含非空的前缀字段。

    Chroma 拒绝空 list 的 metadata 值,因此:
    - source_prefixes 总是非空(每个 chunk 都有 source),始终包含
    - section_prefixes 可能为空(无标题 chunk),仅当非空时包含
    """
    meta: dict[str, object] = {
        "source": ch.source,
        "section": ch.section,
        "text": ch.text,
    }
    sp = path_prefixes(ch.source)
    if sp:
        meta["source_prefixes"] = sp
    secp = section_prefixes(ch.section)
    if secp:
        meta["section_prefixes"] = secp
    return meta


def build_index(
    source_dirs: list[Path],
    *,
    settings: RagSettings,
    rebuild: bool = False,
) -> BuildStats:
    """扫 source_dirs,切 chunk,与库做 diff,只 embed 新增。

    rebuild=True 时,build_store 删旧目录重建(逃生通道)。
    与 search 共用 service 装配 → 建/查 embedding 配置一致。
    """
    store = build_store(settings, fresh=rebuild)
    embedder = build_embedder(settings)
    splitter = build_splitter(settings)

    new_chunks: dict[str, Chunk] = {}
    for root in source_dirs:
        for path in _iter_files(root):
            try:
                doc = build_parser(path).parse(
                    path, source=_relative_source(path, root)
                )
                chunks = splitter.split(doc)
            except Exception as exc:  # noqa: BLE001
                _logger.warning("skip unparseable/unsplittable file %s: %s", path, exc)
                continue
            for chunk in chunks:
                cid = _chunk_id(chunk.source, chunk.section, chunk.text)
                new_chunks[cid] = chunk

    existing_ids = store.existing_ids()
    new_ids = set(new_chunks.keys())

    to_add = new_ids - existing_ids
    to_delete = existing_ids - new_ids
    unchanged = new_ids & existing_ids

    if to_delete:
        store.delete(list(to_delete))
    if to_add:
        add_ids = list(to_add)
        embed_inputs = [
            _embed_text(
                new_chunks[i], embed_with_section=settings.embed_with_section
            )
            for i in add_ids
        ]
        vectors = embedder.embed_documents(embed_inputs)
        metadatas = [_chunk_meta(new_chunks[i]) for i in add_ids]
        store.add(ids=add_ids, vectors=vectors, metadatas=metadatas)

    # hybrid:全量喂 sparse(rank_bm25 无增量、Qdrant sparse 随 update_vectors 覆盖,
    # 不复用 dense 的 to_add diff)。sparse 失败不阻断 build(纯增强层)。
    sparse = build_sparse_retriever(settings)
    if sparse is not None:
        try:
            all_ids = list(new_chunks.keys())
            texts = [new_chunks[i].text for i in all_ids]
            metadatas_all = [_chunk_meta(new_chunks[i]) for i in all_ids]
            sparse.index(all_ids, texts, metadatas_all)
        except ConfigError:
            raise  # 配置错误响亮传播,要求用户 --rebuild
        except Exception:  # noqa: BLE001 — sparse 索引失败不阻断 dense build
            _logger.warning("sparse 索引构建失败,跳过(dense 已建)", exc_info=True)

    return BuildStats(
        added=len(to_add), deleted=len(to_delete), unchanged=len(unchanged)
    )
