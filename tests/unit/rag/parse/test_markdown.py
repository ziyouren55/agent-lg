"""MarkdownParser 状态机单测——重点是围栏边界坑（审核抓到的）。"""
from __future__ import annotations

from pathlib import Path


class TestMarkdownParser:
    def test_heading_levels_1_to_6(self, tmp_path: Path) -> None:
        from agent_lg.rag.parse.markdown import MarkdownParser
        from agent_lg.rag.parse.models import BlockKind

        text = "# H1\n\n## H2\n\n###### H6\n"
        p = tmp_path / "h.md"
        p.write_text(text, encoding="utf-8")
        doc = MarkdownParser().parse(p, source="h.md")
        headings = [b for b in doc.blocks if b.kind == BlockKind.HEADING]
        assert [h.level for h in headings] == [1, 2, 6]
        assert [h.text for h in headings] == ["H1", "H2", "H6"]

    def test_code_fence_becomes_single_code_block(self, tmp_path: Path) -> None:
        from agent_lg.rag.parse.markdown import MarkdownParser
        from agent_lg.rag.parse.models import BlockKind

        text = "para\n\n```\nline1\nline2\n```\n\nafter"
        p = tmp_path / "c.md"
        p.write_text(text, encoding="utf-8")
        doc = MarkdownParser().parse(p, source="c.md")
        code = [b for b in doc.blocks if b.kind == BlockKind.CODE]
        assert len(code) == 1
        assert "line1" in code[0].text and "line2" in code[0].text

    def test_hash_inside_fence_not_treated_as_heading(self, tmp_path: Path) -> None:
        from agent_lg.rag.parse.markdown import MarkdownParser
        from agent_lg.rag.parse.models import BlockKind

        # 围栏内的 # 注释不能被误判成标题（spec 核心保证）
        text = "```python\n# this is a comment\ndef f(): pass\n```\n"
        p = tmp_path / "c.md"
        p.write_text(text, encoding="utf-8")
        doc = MarkdownParser().parse(p, source="c.md")
        assert all(b.kind != BlockKind.HEADING for b in doc.blocks)
        assert len([b for b in doc.blocks if b.kind == BlockKind.CODE]) == 1

    def test_fence_with_info_string_recognized(self, tmp_path: Path) -> None:
        from agent_lg.rag.parse.markdown import MarkdownParser
        from agent_lg.rag.parse.models import BlockKind

        text = "```python\nx = 1\n```\n"
        p = tmp_path / "c.md"
        p.write_text(text, encoding="utf-8")
        doc = MarkdownParser().parse(p, source="c.md")
        assert len([b for b in doc.blocks if b.kind == BlockKind.CODE]) == 1

    def test_unclosed_fence_to_eof(self, tmp_path: Path) -> None:
        from agent_lg.rag.parse.markdown import MarkdownParser
        from agent_lg.rag.parse.models import BlockKind

        # 开围栏后到 EOF 没闭合 → 全归一个 CODE block，不吞成别的
        text = "intro\n\n```\ncode line\nno closing fence\n# not heading"
        p = tmp_path / "c.md"
        p.write_text(text, encoding="utf-8")
        doc = MarkdownParser().parse(p, source="c.md")
        code = [b for b in doc.blocks if b.kind == BlockKind.CODE]
        assert len(code) == 1
        assert "no closing fence" in code[0].text
        assert "# not heading" in code[0].text  # 未闭合内的 # 也不是标题

    def test_tilde_fence_is_known_limitation(self, tmp_path: Path) -> None:
        from agent_lg.rag.parse.markdown import MarkdownParser
        from agent_lg.rag.parse.models import BlockKind

        # 已知局限：~~~ 不识别为围栏 → 当普通文本。回归护栏：断言当前行为。
        text = "~~~\ncode\n~~~\n"
        p = tmp_path / "c.md"
        p.write_text(text, encoding="utf-8")
        doc = MarkdownParser().parse(p, source="c.md")
        assert all(b.kind != BlockKind.CODE for b in doc.blocks)

    def test_text_paragraphs_split_on_blank_lines(self, tmp_path: Path) -> None:
        from agent_lg.rag.parse.markdown import MarkdownParser
        from agent_lg.rag.parse.models import BlockKind

        text = "# T\n\npara one\n\npara two\n"
        p = tmp_path / "t.md"
        p.write_text(text, encoding="utf-8")
        doc = MarkdownParser().parse(p, source="t.md")
        texts = [b for b in doc.blocks if b.kind == BlockKind.TEXT]
        assert [t.text for t in texts] == ["para one", "para two"]

    def test_locator_has_start_line(self, tmp_path: Path) -> None:
        from agent_lg.rag.parse.markdown import MarkdownParser

        text = "# T\n\nbody\n"
        p = tmp_path / "t.md"
        p.write_text(text, encoding="utf-8")
        doc = MarkdownParser().parse(p, source="t.md")
        assert doc.blocks[0].locator["line"] == 1  # 标题在第 1 行
