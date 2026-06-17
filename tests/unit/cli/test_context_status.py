"""tests for agent_lg.cli.context_status"""

from __future__ import annotations

import pytest

from agent_lg.cli.context_status import ContextStatus, format_toolbar


class TestContextStatusPercent:
    def test_zero_used_returns_zero_percent(self) -> None:
        s = ContextStatus(used_tokens=0, total_tokens=200_000, threshold_tokens=180_000)
        assert s.percent == 0.0

    def test_half_used_returns_fifty(self) -> None:
        s = ContextStatus(used_tokens=100_000, total_tokens=200_000, threshold_tokens=180_000)
        assert s.percent == 50.0

    def test_full_used_returns_hundred(self) -> None:
        s = ContextStatus(used_tokens=200_000, total_tokens=200_000, threshold_tokens=180_000)
        assert s.percent == 100.0

    def test_over_full_caps_at_hundred(self) -> None:
        """used > total (理论不该发生,但 chars/4 估算可能短暂超线) 不应炸 / 不应 >100%。"""
        s = ContextStatus(used_tokens=250_000, total_tokens=200_000, threshold_tokens=180_000)
        assert s.percent == 100.0

    def test_zero_total_returns_zero_not_divzero(self) -> None:
        """total=0 不该 ZeroDivisionError; 显示 0% 兜底。"""
        s = ContextStatus(used_tokens=0, total_tokens=0, threshold_tokens=0)
        assert s.percent == 0.0


class TestFormatToolbar:
    """format_toolbar 返回 prompt_toolkit FormattedText 兼容格式 — list[(style, text)]."""

    def _join_text(self, fragments: list[tuple[str, str]]) -> str:
        return "".join(text for _, text in fragments)

    def _styles(self, fragments: list[tuple[str, str]]) -> set[str]:
        return {style for style, _ in fragments}

    def test_low_usage_renders_dim_gray(self) -> None:
        s = ContextStatus(used_tokens=12_453, total_tokens=200_000, threshold_tokens=180_000)
        out = format_toolbar(s)
        assert isinstance(out, list)
        text = self._join_text(out)
        assert "12,453" in text
        assert "200,000" in text
        assert "6.2%" in text
        assert "180,000" in text  # 压缩阈值
        # <60% → 走 ansigray / dim, 不能含 yellow / red
        styles = self._styles(out)
        assert not any("yellow" in s for s in styles)
        assert not any("red" in s for s in styles)

    def test_mid_usage_60_to_90_renders_yellow(self) -> None:
        # 70% = 140k / 200k
        s = ContextStatus(used_tokens=140_000, total_tokens=200_000, threshold_tokens=180_000)
        out = format_toolbar(s)
        text = self._join_text(out)
        assert "70.0%" in text
        styles = self._styles(out)
        assert any("yellow" in s for s in styles)
        assert not any("red" in s for s in styles)

    def test_high_usage_90_plus_renders_red(self) -> None:
        # 95% = 190k / 200k
        s = ContextStatus(used_tokens=190_000, total_tokens=200_000, threshold_tokens=180_000)
        out = format_toolbar(s)
        text = self._join_text(out)
        assert "95.0%" in text
        styles = self._styles(out)
        assert any("red" in s for s in styles)

    def test_boundary_60_percent_is_yellow(self) -> None:
        """边界值: 60% 严格 → yellow (>=60); <60% → 灰。"""
        s = ContextStatus(used_tokens=120_000, total_tokens=200_000, threshold_tokens=180_000)
        out = format_toolbar(s)
        styles = self._styles(out)
        assert any("yellow" in s for s in styles)

    def test_boundary_90_percent_is_red(self) -> None:
        """边界值: 90% → red (>=90)."""
        s = ContextStatus(used_tokens=180_000, total_tokens=200_000, threshold_tokens=180_000)
        out = format_toolbar(s)
        styles = self._styles(out)
        assert any("red" in s for s in styles)

    def test_zero_first_turn_renders_zero_percent(self) -> None:
        """首轮 used=0 应显示 0 / total (0.0%) 而非空字符串或异常。"""
        s = ContextStatus(used_tokens=0, total_tokens=200_000, threshold_tokens=180_000)
        out = format_toolbar(s)
        text = self._join_text(out)
        assert "0 / 200,000" in text
        assert "0.0%" in text
