"""BlockAwareSplitter 单测——核心算法 + 审核抓到的时序 bug 的回归。"""
from __future__ import annotations

import pytest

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
            # 准确计量：joined 文本不超 chunk_size
            assert count_tokens(c.text) <= 12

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

        # 三个各 ~3-4 token 的块，chunk_size=12，overlap=5（能够背书 block-level）
        # 块1: 3tok → chunk1: "alpha beta gamma" (3t)
        # 块2: 4tok → current 3+4=7 ≤ 12，聚合成 chunk
        # 块3: 3tok → current 7+3=10 ≤ 12，仍聚合
        # 块4: 3tok → current 10+3=13 > 12，flush chunk1="alpha\n\ndelta\n\neta"
        #       tail_overlap budget 5 → pick backwards: "eta"(3) ≤ 5 ✓，"delta"(4): 3+4=7>5 ✗
        #       carry ["eta"] (3t) back
        # 块4 append: current = ["eta"] (3t)
        # Result: chunks[1] should have "eta" from overlap, then "iota"
        blocks = [
            Block(text="alpha beta gamma", kind=BlockKind.TEXT),
            Block(text="delta epsilon zeta", kind=BlockKind.TEXT),
            Block(text="eta theta iota", kind=BlockKind.TEXT),
            Block(text="kappa lambda mu", kind=BlockKind.TEXT),
        ]
        chunks = BlockAwareSplitter(chunk_size=12, chunk_overlap=5).split(_doc(blocks))
        assert len(chunks) >= 2
        # 块级 overlap = 完整段落：第二个 chunk 应以前一 chunk 尾部的【完整块】开头，
        # 而非半句话。overlap budget 5 → tail_overlap 携带 "eta theta iota"(3t) 整块回来。
        assert chunks[1].text.startswith("eta theta iota")

    def test_code_block_never_used_as_overlap(self) -> None:
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        # 一个大代码块（> chunk_size），然后一个文本块
        # 代码块会 flush 并独占一个 chunk（不作 overlap）
        # 后续文本块应该不包含代码块内容（因为 tail_overlap 会 break on CODE）
        code_text = "```\n" + "\n".join(f"line_{i} = {i}" for i in range(50)) + "\n```"
        blocks = [
            Block(text=code_text, kind=BlockKind.CODE),
            Block(text="following paragraph text here", kind=BlockKind.TEXT),
        ]
        chunks = BlockAwareSplitter(chunk_size=50, chunk_overlap=8).split(_doc(blocks))
        # 后续 chunk 不应把代码内容作 overlap 抄进来（tail_overlap 遇 CODE 即停）
        text_chunk = next(c for c in chunks if "following paragraph" in c.text)
        assert "line_0 = 0" not in text_chunk.text
        # 代码块独占一个 chunk
        code_chunks = [c for c in chunks if "line_0 = 0" in c.text]
        assert len(code_chunks) == 1

    def test_no_header_txt_section_empty_and_block_boundary(self) -> None:
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        # "plain one" = 2 tokens, "plain two" = 2 tokens; joined = 5 tokens (NOT 4)
        blocks = [
            Block(text="plain one", kind=BlockKind.TEXT),
            Block(text="plain two", kind=BlockKind.TEXT),
        ]
        chunks = BlockAwareSplitter(chunk_size=4, chunk_overlap=0).split(_doc(blocks))
        assert all(c.section == "" for c in chunks)
        # 准确计量下 2+2 拼接=5 > 4 预算 → 两块各自成 chunk，边界落在 block 边界
        assert len(chunks) == 2
        all_texts = {c.text for c in chunks}
        assert "plain one" in all_texts and "plain two" in all_texts

    def test_overlap_carry_never_exceeds_budget(self) -> None:
        # 全分支 review 回归：flush 带回 overlap 块后，下一个大块不得让 chunk 超预算。
        # 复现场景：~74t 小块 + ~470t 大块，chunk_size=512 chunk_overlap=75。
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        small = " ".join(["tok"] * 74)
        big = " ".join(["word"] * 470)
        blocks = [
            Block(text=small, kind=BlockKind.TEXT),
            Block(text=big, kind=BlockKind.TEXT),
        ]
        chunks = BlockAwareSplitter(chunk_size=512, chunk_overlap=75).split(_doc(blocks))
        for c in chunks:
            # 每个块本身都不超 512（single-oversize 例外不适用），故每个 chunk 必 ≤ 512
            assert count_tokens(c.text) <= 512

    def test_overlap_ge_size_raises_configerror(self) -> None:
        # 全分支 review 回归：overlap>=size 必须构造时报错，不能静默跳文件。
        from agent_lg.errors.types import ConfigError
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        with pytest.raises(ConfigError):
            BlockAwareSplitter(chunk_size=10, chunk_overlap=20)
        with pytest.raises(ConfigError):
            BlockAwareSplitter(chunk_size=10, chunk_overlap=10)  # 相等也不行

    def test_consecutive_headings_no_duplicate_body(self) -> None:
        # Bug1 回归:连续 HEADING 之间的正文,overlap 携带下不得被反复 emit。
        # 复现 problems 里 [heading, text, heading, heading, heading] 序列。
        from agent_lg.rag.split.block_aware import BlockAwareSplitter

        doc = _doc(
            [
                Block(text="H1", kind=BlockKind.HEADING, level=1),
                Block(text="the only body paragraph here", kind=BlockKind.TEXT),
                Block(text="H2", kind=BlockKind.HEADING, level=2),
                Block(text="H3", kind=BlockKind.HEADING, level=3),
                Block(text="H4", kind=BlockKind.HEADING, level=2),
            ]
        )
        # overlap>0 才会触发 overlap 携带路径(Bug1 前提)
        chunks = BlockAwareSplitter(chunk_size=512, chunk_overlap=5).split(doc)
        # 那段正文只应出现在一个 chunk(不再 text 相同、section 不同重复出现)
        hits = [c for c in chunks if "the only body paragraph here" in c.text]
        assert len(hits) == 1
