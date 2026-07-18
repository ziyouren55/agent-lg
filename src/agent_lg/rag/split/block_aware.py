"""结构感知贪心聚合切分。

算法见 spec §3。关键时序（审核抓到的 bug，此处定死）：
- HEADING：先 flush（用旧 section_path）再更新路径 —— 否则旧内容打新标题 section。
- flush 后 current 含 overlap 块 —— 否则丢失前块内容。
- flush 空 current 是 no-op —— 否则连续标题/开头/收尾 emit 空 chunk。
- 代码块原子（超长独占、不作 overlap）；overlap 块级 + 预算封顶。
- 预算用 joined 文本计量（_join）—— 否则 separator token 系统超预算。
"""
from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent_lg.errors.types import ConfigError
from agent_lg.rag.parse.models import Block, BlockKind, ParsedDocument
from agent_lg.rag.splitter import Chunk
from agent_lg.rag.tokenizer import count_tokens


class BlockAwareSplitter:
    """结构感知贪心聚合，按 token 计量。"""

    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        if chunk_overlap >= chunk_size:
            raise ConfigError(
                f"chunk_overlap ({chunk_overlap}) 必须小于 chunk_size ({chunk_size})"
            )
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def split(self, doc: ParsedDocument) -> list[Chunk]:
        out: list[Chunk] = []
        section_path: list[str] = []
        current: list[Block] = []
        has_new_content = False  # 自上次 flush 起是否 append 过新 block

        def _join(blocks: list[Block]) -> str:
            """Join blocks with \n\n separator — single source of truth for chunk text."""
            return "\n\n".join(b.text for b in blocks)

        def make_chunk(blocks: list[Block], section: str) -> Chunk:
            return Chunk(
                text=_join(blocks),
                section=section,
                source=doc.source,
            )

        def tail_overlap(blocks: list[Block]) -> list[Block]:
            picked: list[Block] = []
            tokens = 0
            for b in reversed(blocks):
                if b.kind == BlockKind.CODE:
                    break
                t = count_tokens(b.text)
                if tokens + t > self._chunk_overlap:
                    break
                picked.append(b)
                tokens += t
            return list(reversed(picked))

        def flush_current() -> None:
            nonlocal current, has_new_content
            if not current:
                return
            if not has_new_content:
                # current 纯粹是上次 flush 携带的 overlap,无本 chunk 新增正文
                # (连续 HEADING 之间无正文)→ 不重复 emit,保持 current 待后续真正内容
                return
            section = " > ".join(section_path)
            out.append(make_chunk(current, section))
            overlap_blocks = tail_overlap(current)
            current = list(overlap_blocks)
            has_new_content = False

        for block in doc.blocks:
            if block.kind == BlockKind.HEADING:
                flush_current()  # ① 先用旧 section_path 收口
                lvl = block.level or 1
                section_path[:] = section_path[: lvl - 1] + [block.text]  # ② 再更新
                continue

            block_tokens = count_tokens(block.text)

            if block.kind == BlockKind.CODE and block_tokens > self._chunk_size:
                flush_current()
                out.append(make_chunk([block], " > ".join(section_path)))
                continue

            if block.kind == BlockKind.TEXT and block_tokens > self._chunk_size:
                flush_current()
                secondary = RecursiveCharacterTextSplitter(
                    chunk_size=self._chunk_size,
                    chunk_overlap=self._chunk_overlap,
                    separators=["\n```", "\n\n", "\n", " ", ""],
                    length_function=count_tokens,
                )
                section = " > ".join(section_path)
                for sub in secondary.split_text(block.text):
                    out.append(
                        make_chunk([Block(text=sub, kind=BlockKind.TEXT)], section)
                    )
                continue

            if current and count_tokens(_join(current + [block])) > self._chunk_size:
                flush_current()
                # flush 带回的 overlap 块 + 本块若仍超预算 → 丢弃 overlap 携带，
                # 本块另起一个 chunk（否则 chunk 会因 overlap 而超预算，违反契约）。
                if current and count_tokens(_join(current + [block])) > self._chunk_size:
                    current = []
            current.append(block)
            has_new_content = True

        flush_current()
        return out
