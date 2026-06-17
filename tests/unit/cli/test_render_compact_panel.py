"""tests for _render_compact_status 两行式 panel."""

from __future__ import annotations

import io

from rich.console import Console
from rich.text import Text

from agent_lg.cli.render import PanelRenderer


def _make_renderer() -> PanelRenderer:
    console = Console(file=io.StringIO(), force_terminal=False, no_color=True)
    return PanelRenderer(console=console, debug=False)


def _compact_event(
    *,
    noop: bool = False,
    noop_reason: str | None = None,
    breaker_tripped: bool = False,
    tokens_before: int = 100_000,
    tokens_after: int = 15_000,
    kept_turns: int = 2,
    kept_steps: int = 0,
    tail_tokens: int = 5_000,
    head_tool_results_truncated: int = 0,
    head_chars_saved_for_summary: int = 0,
    has_prior_summary: bool = False,
    old_summary_chars: int = 0,
    streak_after: int = 0,
    tail_budget_tokens: int = 8_000,
) -> dict:
    return dict(
        noop=noop, noop_reason=noop_reason, breaker_tripped=breaker_tripped,
        tokens_before=tokens_before, tokens_after=tokens_after,
        kept_turns=kept_turns, kept_steps=kept_steps, tail_tokens=tail_tokens,
        head_tool_results_truncated=head_tool_results_truncated,
        head_chars_saved_for_summary=head_chars_saved_for_summary,
        has_prior_summary=has_prior_summary, old_summary_chars=old_summary_chars,
        streak_after=streak_after, tail_budget_tokens=tail_budget_tokens,
    )


def _render_to_text(event_data: dict) -> str:
    renderer = _make_renderer()
    fake_event = {"data": {"output": {"compact_events": [event_data]}}}
    renderables = renderer._render_compact_status(fake_event)
    parts = []
    for r in renderables:
        if isinstance(r, Text):
            parts.append(r.plain)
        else:
            parts.append(str(r))
    return " ".join(parts)


def test_success_line1_shows_token_counts() -> None:
    text = _render_to_text(_compact_event(tokens_before=100_000, tokens_after=15_000))
    assert "100,000" in text
    assert "15,000" in text


def test_success_line2_shows_kept_turns() -> None:
    text = _render_to_text(_compact_event(kept_turns=2, kept_steps=0))
    assert "turn" in text


def test_success_line2_shows_kept_steps_when_nonzero() -> None:
    text = _render_to_text(_compact_event(kept_turns=1, kept_steps=3))
    assert "step" in text


def test_success_line2_truncated_segment_present() -> None:
    text = _render_to_text(_compact_event(
        head_tool_results_truncated=3,
        head_chars_saved_for_summary=18_000,
    ))
    assert "截" in text or "工具" in text


def test_success_line2_truncated_segment_absent_when_zero() -> None:
    text = _render_to_text(_compact_event(head_tool_results_truncated=0))
    assert "截" not in text
    assert "工具" not in text


def test_success_line2_mode_b_segment_present() -> None:
    text = _render_to_text(_compact_event(has_prior_summary=True, old_summary_chars=1200))
    assert "mode B" in text or "B" in text


def test_success_line2_mode_b_absent_first_time() -> None:
    text = _render_to_text(_compact_event(has_prior_summary=False))
    assert "mode B" not in text


def test_success_line2_streak_absent_when_zero() -> None:
    text = _render_to_text(_compact_event(streak_after=0))
    assert "streak" not in text


def test_success_line2_streak_present_when_nonzero() -> None:
    text = _render_to_text(_compact_event(streak_after=1))
    assert "streak" in text
