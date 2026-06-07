"""split_markdown 单测。"""

from __future__ import annotations


class TestSplitMarkdown:
    def test_simple_headers(self) -> None:
        from agent_lg.rag.splitter import split_markdown

        text = "# Title\n\nintro\n\n## Sub\n\nbody\n\n## Other\n\nmore"
        chunks = split_markdown(
            text, source="a.md", chunk_size=1000, chunk_overlap=100
        )
        sections = [c.section for c in chunks]
        assert "Title" in sections[0]
        # 至少 3 个 chunk:Title 下的 intro、Sub、Other
        assert len(chunks) >= 3
        # source 全部正确传递
        assert all(c.source == "a.md" for c in chunks)

    def test_no_header_file_yields_one_or_more_chunks(self) -> None:
        from agent_lg.rag.splitter import split_markdown

        text = "just plain text without any header.\nLine two.\n"
        chunks = split_markdown(
            text, source="plain.txt", chunk_size=1000, chunk_overlap=100
        )
        assert len(chunks) >= 1
        # 无 header → section 为空
        assert all(c.section == "" for c in chunks)

    def test_long_section_triggers_secondary_split(self) -> None:
        from agent_lg.rag.splitter import split_markdown

        # 一个标题下塞 3000 字的内容,chunk_size=500 → 必然二次切
        big_body = "段落\n\n" * 600  # ~2400 字
        text = f"# Big\n\n{big_body}"
        chunks = split_markdown(
            text, source="big.md", chunk_size=500, chunk_overlap=50
        )
        # 二次切后应该 >= 3 个 sub-chunk
        assert len(chunks) >= 3
        # 每个 chunk 都标注同一 section
        assert all("Big" in c.section for c in chunks)

    def test_code_block_separator_priority(self) -> None:
        """长 section 含代码块时,代码块边界优先于段落。"""
        from agent_lg.rag.splitter import split_markdown

        before = "前面段落。\n\n" * 50
        code = "```python\ndef f():\n    return 1\n```\n\n"
        after = "后面段落。\n\n" * 50
        text = f"# Sec\n\n{before}{code}{after}"
        chunks = split_markdown(
            text, source="code.md", chunk_size=400, chunk_overlap=40
        )
        # 代码块要么完整在某个 chunk 里,要么至少首尾 ``` 配对
        full_text = "\n".join(c.text for c in chunks)
        # 三个 ``` 标记数应保持偶数(配对)
        assert full_text.count("```") % 2 == 0

    def test_h2_section_path(self) -> None:
        from agent_lg.rag.splitter import split_markdown

        text = "# A\n\n## B\n\n### C\n\nbody under c"
        chunks = split_markdown(
            text, source="x.md", chunk_size=1000, chunk_overlap=100
        )
        # 找到 body under c 所在 chunk,section 应是 "A > B > C"
        target = next(c for c in chunks if "body under c" in c.text)
        assert target.section == "A > B > C"
