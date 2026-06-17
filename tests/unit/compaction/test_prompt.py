"""tests for compaction/prompt.py — 单模板条件渲染."""

from __future__ import annotations

from agent_lg.compaction.prompt import build_summary_system_prompt


def test_first_time_no_old_summary_section_absent() -> None:
    """old_summary=None → prompt 不含老摘要槽段。"""
    prompt = build_summary_system_prompt(max_chars=2000, old_summary=None)
    assert "老摘要" not in prompt
    assert "上次压缩" not in prompt


def test_first_time_still_has_7_headings() -> None:
    """首次压缩时 7 个一级标题仍然存在。"""
    prompt = build_summary_system_prompt(max_chars=2000, old_summary=None)
    for heading in ("## 目标", "## 约束", "## 已完成进度", "## 关键决策",
                    "## 下一步", "## 关键上下文", "## 涉及文件"):
        assert heading in prompt, f"missing heading: {heading}"


def test_second_time_old_summary_section_present() -> None:
    """old_summary 非 None → prompt 含老摘要槽段。"""
    prompt = build_summary_system_prompt(max_chars=2000, old_summary="## 目标\n旧目标")
    assert "老摘要" in prompt
    assert "## 目标\n旧目标" in prompt


def test_second_time_can_rewrite_instruction_present() -> None:
    """mode B 时 prompt 含'可重写'或'越老'语义。"""
    prompt = build_summary_system_prompt(max_chars=2000, old_summary="旧摘要")
    assert "重写" in prompt or "越老" in prompt


def test_max_chars_rendered_in_prompt() -> None:
    """max_chars 值被渲染进 prompt 中。"""
    prompt = build_summary_system_prompt(max_chars=9999, old_summary=None)
    assert "9999" in prompt


def test_old_summary_with_quotes_not_broken() -> None:
    """old_summary 含引号不应 crash。"""
    prompt = build_summary_system_prompt(max_chars=500, old_summary='summary with "quotes"')
    assert 'summary with "quotes"' in prompt


def test_old_summary_with_braces_not_broken() -> None:
    """old_summary 含 {} 和引号不应 crash 且内容不被破坏。"""
    old_summary = 'summary with {"key": "value"} braces'
    prompt = build_summary_system_prompt(max_chars=500, old_summary=old_summary)
    # 原文必须原样出现 — 不应 crash,也不应变成 {{...}}
    assert old_summary in prompt
    assert "{{" not in prompt
    assert "}}" not in prompt
