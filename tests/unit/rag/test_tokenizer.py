"""rag.tokenizer.count_tokens 单测。"""
from __future__ import annotations

import pytest


class TestCountTokens:
    def test_nonempty_text_matches_tiktoken(self) -> None:
        from agent_lg.rag.tokenizer import count_tokens

        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        text = "hello world 你好世界"
        assert count_tokens(text) == len(enc.encode(text))

    def test_empty_text(self) -> None:
        from agent_lg.rag.tokenizer import count_tokens

        # 空串 tiktoken 编码为 0 个 token
        assert count_tokens("") == 0

    def test_fallback_when_tiktoken_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import agent_lg.rag.tokenizer as tok

        # 模拟 tiktoken 未安装：_ENC 为 None → chars//4 兜底，且至少 1
        monkeypatch.setattr(tok, "_ENC", None)
        assert tok.count_tokens("abcdefgh") == 2  # 8 // 4
        assert tok.count_tokens("a") == 1  # max(1, 0)
