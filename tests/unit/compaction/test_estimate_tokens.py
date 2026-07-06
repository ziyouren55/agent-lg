"""tests for estimate_tokens + TokenEstimate (token 估算分层)."""

from __future__ import annotations

import json

import pytest

from agent_lg.compaction.estimate import (
    TokenEstimate,
    build_tools_schema_text,
    estimate_chars,
    estimate_tokens,
)
from agent_lg.transcript.parts import (
    AssistantText,
    Cancelled,
    Compaction,
    StepStart,
    ToolCall,
    ToolResult,
    TurnEnd,
    UserText,
)


# ─── helpers ─────────────────────────────────────────────────────────────────

def _user(text: str) -> UserText:
    return UserText(content=text)


def _assistant(text: str) -> AssistantText:
    return AssistantText(content=text)


def _tool_call(name: str = "read", args: dict | None = None) -> ToolCall:
    return ToolCall(tool_call_id="c1", tool_name=name, args=args or {})


def _tool_result(content: str, name: str = "read") -> ToolResult:
    return ToolResult(tool_call_id="c1", tool_name=name, content=content)


# ─── core API tests ──────────────────────────────────────────────────────────

class TestEstimateTokensTokenizerPath:
    """tiktoken 可用时走 tokenizer 路径,返 precision='tokenizer'。"""

    def test_returns_token_estimate_dataclass(self) -> None:
        result = estimate_tokens([_user("hello")])
        assert isinstance(result, TokenEstimate)
        assert isinstance(result.tokens, int)
        assert result.precision == "tokenizer"

    def test_empty_transcript_zero_tokens(self) -> None:
        result = estimate_tokens([])
        assert result.tokens == 0
        assert result.precision == "tokenizer"

    def test_calibration_explicit_1_4(self) -> None:
        """显式 calibration=1.4 应用到 raw token 数。

        long enough text 让 raw 远 > 1,1.4 系数明显。
        """
        text = "你好,这是一段中文测试文本,包含足够字符让 tokenizer 编码出多个 token。" * 5
        raw_result = estimate_tokens([_user(text)], calibration=1.0)
        cal_result = estimate_tokens([_user(text)], calibration=1.4)
        # 1.4 倍校准后 tokens 应增加约 40% (整数截断,允许 ±2 容差)
        expected = int(raw_result.tokens * 1.4)
        assert abs(cal_result.tokens - expected) <= 2

    def test_calibration_explicit_param(self) -> None:
        """calibration 参数可覆盖,不同值返不同结果。"""
        text = "test " * 100  # 让 raw token 数明显
        a = estimate_tokens([_user(text)], calibration=1.0)
        b = estimate_tokens([_user(text)], calibration=2.0)
        assert b.tokens > a.tokens
        # b 约为 a 的 2 倍 (整数截断容差)
        assert abs(b.tokens - 2 * a.tokens) <= 2


class TestEstimateTokensSerializerConsistency:
    """_serialize_for_tokenize 与 estimate_chars 口径一致 — 都跳过 StepStart/TurnEnd/Compaction/Cancelled。"""

    def test_skipped_part_types_dont_affect_tokens(self) -> None:
        """加 StepStart/TurnEnd/Compaction/Cancelled 不影响 token 数。"""
        base = [_user("text")]
        with_skipped = [
            _user("text"),
            StepStart(),
            TurnEnd(),
            Compaction(tail_start_id="x"),
            Cancelled(reason="test"),
        ]
        a = estimate_tokens(base)
        b = estimate_tokens(with_skipped)
        assert a.tokens == b.tokens

    def test_tool_call_tokenizes_name_and_args(self) -> None:
        """ToolCall 的 tool_name + args(json) 都计入 tokens。"""
        empty_args = estimate_tokens([_tool_call("read", {})])
        with_args = estimate_tokens([_tool_call("read", {"path": "/tmp/file"})])
        assert with_args.tokens > empty_args.tokens

    def test_tool_result_content_tokenizes(self) -> None:
        small = estimate_tokens([_tool_result("ok")])
        big = estimate_tokens([_tool_result("ok " * 200)])
        assert big.tokens > small.tokens


class TestEstimateTokensCharsFallback:
    """tiktoken 不可用时退到 chars//4,precision='chars',无 calibration 应用。"""

    def test_chars_fallback_when_enc_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """模拟 _ENC=None,走 chars/4 兜底。"""
        from agent_lg.compaction import estimate as est_module
        monkeypatch.setattr(est_module, "_ENC", None)

        transcript = [_user("hello world " * 20)]
        result = estimate_tokens(transcript)
        # chars 路径不应用 calibration
        expected = estimate_chars(transcript) // 4
        assert result.tokens == expected
        assert result.precision == "chars"

    def test_chars_fallback_ignores_calibration(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """chars 路径不应用 calibration — 不同 calibration 都返同 tokens。"""
        from agent_lg.compaction import estimate as est_module
        monkeypatch.setattr(est_module, "_ENC", None)

        transcript = [_user("test " * 50)]
        a = estimate_tokens(transcript, calibration=1.0)
        b = estimate_tokens(transcript, calibration=2.0)
        assert a.tokens == b.tokens
        assert a.precision == "chars"



class TestEstimateCharsUnchanged:
    """estimate_chars 保留,行为不变。"""

    def test_estimate_chars_still_works(self) -> None:
        result = estimate_chars([_user("hello"), _assistant("world")])
        assert result == 10  # 5 + 5


class TestBuildToolsSchemaText:
    def test_none_returns_none(self) -> None:
        assert build_tools_schema_text(None) is None

    def test_empty_list_returns_none(self) -> None:
        assert build_tools_schema_text([]) is None

    def test_returns_non_empty_str_for_real_tool(self) -> None:
        from langchain_core.tools import tool

        @tool
        def add(a: int, b: int) -> int:
            """Add two integers."""
            return a + b

        text = build_tools_schema_text([add])
        assert isinstance(text, str)
        assert "add" in text
        # OpenAI function-calling JSON schema 里必有这两把关键字
        assert "parameters" in text or "input_schema" in text


class TestEstimateTokensWithToolsSchema:
    def test_tools_schema_text_increases_tokens(self) -> None:
        """传 tools_schema_text 后 tokens 应显著大于不传的情况。"""
        transcript = [UserText(content="hello")]
        no_tools = estimate_tokens(transcript, calibration=1.0)
        with_tools = estimate_tokens(
            transcript,
            calibration=1.0,
            tools_schema_text='[{"name":"add","description":"Add two integers","parameters":{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}}}}]',
        )
        assert with_tools.tokens > no_tools.tokens
        assert with_tools.precision == "tokenizer"

    def test_none_tools_schema_text_matches_baseline(self) -> None:
        """tools_schema_text=None 时行为跟不传参完全一致（回归护栏）。"""
        transcript = [UserText(content="hello world")]
        a = estimate_tokens(transcript, calibration=1.0)
        b = estimate_tokens(transcript, calibration=1.0, tools_schema_text=None)
        assert a.tokens == b.tokens
        assert a.precision == b.precision

    def test_system_prompt_text_increases_tokens(self) -> None:
        """传 system_prompt_text 后 tokens 应显著大于不传的情况。"""
        transcript = [UserText(content="hello")]
        base = estimate_tokens(transcript, calibration=1.0)
        with_sys = estimate_tokens(
            transcript,
            calibration=1.0,
            system_prompt_text="You are a helpful assistant. " * 50,
        )
        assert with_sys.tokens > base.tokens
        assert with_sys.precision == "tokenizer"

    def test_tools_schema_and_system_prompt_stack(self) -> None:
        """tools_schema_text 与 system_prompt_text 应叠加,而非互相覆盖。"""
        transcript = [UserText(content="x")]
        tools_only = estimate_tokens(
            transcript, calibration=1.0,
            tools_schema_text='[{"name":"foo","description":"bar"}]',
        )
        sys_only = estimate_tokens(
            transcript, calibration=1.0,
            system_prompt_text="You are helpful.",
        )
        both = estimate_tokens(
            transcript, calibration=1.0,
            tools_schema_text='[{"name":"foo","description":"bar"}]',
            system_prompt_text="You are helpful.",
        )
        assert both.tokens > tools_only.tokens
        assert both.tokens > sys_only.tokens

    def test_none_system_prompt_matches_baseline(self) -> None:
        """system_prompt_text=None 时与不传等价（回归护栏）。"""
        transcript = [UserText(content="hello")]
        a = estimate_tokens(transcript, calibration=1.0)
        b = estimate_tokens(transcript, calibration=1.0, system_prompt_text=None)
        assert a.tokens == b.tokens
