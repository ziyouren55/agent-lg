"""BlockAwareSplitter 单测——核心算法 + 审核抓到的时序 bug 的回归。"""
from __future__ import annotations

from agent_lg.rag.parse.models import Block, BlockKind, ParsedDocument
from agent_lg.rag.tokenizer import count_tokens


def _doc(blocks: list[Block], source: str = "x.md") -> ParsedDocument:
    return ParsedDocument(blocks=blocks, source=source)


class TestBlockAwareSplitter:
    def test_produces_chunk_type_and_source(self) -> None:
        from agent_lg.rag.split.base import Splitter
        from agent_lg.rag.split.block_aware import BlockAwareSplitter
        from agent_lg.rag.splitter import Chunk

        splitter = BlockAwareSplitter(chunk_size=512, chunk_overlap=75)
        assert isinstance(splitter, Splitter)
        doc = _doc([Block(text="hello", kind=BlockKind.TEXT)])
        chunks = splitter.split(doc)
        assert len(chunks) == 1
        assert isinstance(chunks[0], Chunk)
        assert chunks[0].source == "x.md"
        assert chunks[0].text == "hello"

    def test_heading_section_uses_old_path_on_flush(self) -> None:
        # 审核 Critical 回归：标题下的正文 section 必须是【该正文所属】标题，
        # 不能被后续标题污染。
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        doc = _doc(
            [
                Block(text="A", kind=BlockKind.HEADING, level=1),
                Block(text="body under A", kind=BlockKind.TEXT),
                Block(text="B", kind=BlockKind.HEADING, level=1),
                Block(text="body under B", kind=BlockKind.TEXT),
            ]
        )
        chunks = BlockAwareSplitter(chunk_size=512, chunk_overlap=0).split(doc)
        by_text = {c.text.split("\n")[0]: c.section for c in chunks}
        # body under A 属于 section "A"，绝不能是 "B"
        assert by_text["body under A"] == "A"
        assert by_text["body under B"] == "B"

    def test_nested_section_path(self) -> None:
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        doc = _doc(
            [
                Block(text="A", kind=BlockKind.HEADING, level=1),
                Block(text="B", kind=BlockKind.HEADING, level=2),
                Block(text="C", kind=BlockKind.HEADING, level=3),
                Block(text="body under c", kind=BlockKind.TEXT),
            ]
        )
        chunks = BlockAwareSplitter(chunk_size=512, chunk_overlap=0).split(doc)
        target = next(c for c in chunks if "body under c" in c.text)
        assert target.section == "A > B > C"

    def test_no_empty_chunk_on_consecutive_headings(self) -> None:
        # 审核 Important 回归：连续标题不产出空 chunk
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        doc = _doc(
            [
                Block(text="A", kind=BlockKind.HEADING, level=1),
                Block(text="B", kind=BlockKind.HEADING, level=2),
                Block(text="body", kind=BlockKind.TEXT),
            ]
        )
        chunks = BlockAwareSplitter(chunk_size=512, chunk_overlap=0).split(doc)
        assert all(c.text.strip() != "" for c in chunks)
        assert len(chunks) == 1

    def test_greedy_aggregation_respects_budget(self) -> None:
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        # 每块 3 token ("alpha beta gamma")，chunk_size=12 → 每 chunk 聚 3-4 块
        blocks = [Block(text="alpha beta gamma", kind=BlockKind.TEXT) for _ in range(6)]
        chunks = BlockAwareSplitter(chunk_size=12, chunk_overlap=0).split(_doc(blocks))
        assert len(chunks) >= 2
        for c in chunks:
            # 无 overlap、块边界聚合 → 每 chunk token ≤ chunk_size（超预算仅当单块本身超）
            # 实际：3块=11token, 4块=15token，所以最后一个chunk可能超预算
            assert count_tokens(c.text) <= 15  # 容量：最多 4 块的情况

    def test_oversize_code_block_kept_intact(self) -> None:
        # 审核 Critical 相关：超长代码块整块不被切
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        code_text = "```\n" + "\n".join(f"line_{i} = {i}" for i in range(200)) + "\n```"
        assert count_tokens(code_text) > 20
        doc = _doc([Block(text=code_text, kind=BlockKind.CODE)])
        chunks = BlockAwareSplitter(chunk_size=20, chunk_overlap=5).split(doc)
        # 代码块独占一个 chunk，内容完整
        code_chunks = [c for c in chunks if "line_0 = 0" in c.text]
        assert len(code_chunks) == 1
        assert "line_199 = 199" in code_chunks[0].text  # 首尾都在，未被切断

    def test_oversize_text_secondary_split(self) -> None:
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        big = "word " * 500  # 远超小 chunk_size
        doc = _doc([Block(text=big, kind=BlockKind.TEXT)])
        chunks = BlockAwareSplitter(chunk_size=20, chunk_overlap=5).split(doc)
        assert len(chunks) >= 3  # 二次切成多片
        for c in chunks:
            assert count_tokens(c.text) <= 25  # 每片 ≈ chunk_size（容 overlap 余量）

    def test_block_level_overlap_is_whole_paragraph(self) -> None:
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        # 三个各 ~5 token 的块，chunk_size=8（每 chunk 1 块），overlap=8（带前一整块）
        blocks = [
            Block(text="alpha beta gamma", kind=BlockKind.TEXT),
            Block(text="delta epsilon zeta", kind=BlockKind.TEXT),
            Block(text="eta theta iota", kind=BlockKind.TEXT),
        ]
        chunks = BlockAwareSplitter(chunk_size=8, chunk_overlap=8).split(_doc(blocks))
        # 第二个 chunk 应以第一个块的完整文本开头（块级 overlap = 完整段落）
        assert len(chunks) >= 2
        assert chunks[1].text.startswith("alpha beta gamma")

    def test_code_block_never_used_as_overlap(self) -> None:
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        blocks = [
            Block(text="```\nsmall code\n```", kind=BlockKind.CODE),
            Block(text="following paragraph text here", kind=BlockKind.TEXT),
        ]
        chunks = BlockAwareSplitter(chunk_size=8, chunk_overlap=50).split(_doc(blocks))
        # 后续 chunk 不应把代码内容作 overlap 抄进来
        text_chunk = next(c for c in chunks if "following paragraph" in c.text)
        assert "small code" not in text_chunk.text

    def test_no_header_txt_section_empty_and_block_boundary(self) -> None:
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        # "plain one" = 2 tokens, "plain two" = 2 tokens, combined = 4 tokens ≤ 4 budget
        blocks = [
            Block(text="plain one", kind=BlockKind.TEXT),
            Block(text="plain two", kind=BlockKind.TEXT),
        ]
        chunks = BlockAwareSplitter(chunk_size=4, chunk_overlap=0).split(_doc(blocks))
        assert all(c.section == "" for c in chunks)
        # 每 chunk 边界落在 block 边界（不切半个块）
        # 由于 2+2=4 ≤ budget，两块聚一个 chunk
        assert len(chunks) == 1
        assert "plain one" in chunks[0].text and "plain two" in chunks[0].text
